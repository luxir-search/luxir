// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectFile.h"

namespace luxir {

void ObjectFileWrites::cancel(std::string_view name, bool prefix) noexcept {
  std::lock_guard lock(mutex);
  for (auto i = active.lower_bound(name); i != active.end(); ++i) {
    if (prefix ? !i->first.starts_with(name) : i->first != name) break;
    i->second.request_stop();
  }
}

void ObjectFileWrites::stop() noexcept {
  std::lock_guard lock(mutex);
  stopped = true;
  for (auto& entry : active) entry.second.request_stop();
  try { if (wake) wake(); } catch (...) {}
}

void ObjectFileWrites::notifyFailure() {
  std::lock_guard lock(mutex);
  if (wake) wake();
}

ObjectFile::ObjectFile(std::string_view name, std::string_view key, std::shared_ptr<ObjectStore> store,
                       std::shared_ptr<ObjectFileWrites> owner, UploadLane lane)
    : File(name), store(std::move(store)), owner(std::move(owner)),
      upload(createObject(*this->store, key, lane, cancellation.get_token(),
                          [registry = this->owner] { registry->notifyFailure(); })) {
  std::lock_guard lock(this->owner->mutex);
  registration = this->owner->active.emplace(name, cancellation);
  if (this->owner->stopped) cancellation.request_stop();
}

ObjectFile::~ObjectFile() {
  std::lock_guard lock(owner->mutex);
  owner->active.erase(registration);
}

File::PendingWrite ObjectFile::pendingWrite() const noexcept {
  if (finishAttempted) return {};
  return {upload.firstBegin(), upload.firstFailure()};
}

namespace {
FileIOException::Retry retryHint(const std::exception& error) {
  auto* failure = dynamic_cast<const ObjectStoreError*>(&error);
  return failure && failure->kind() == ObjectStoreError::Kind::RETRY_EXHAUSTED ? FileIOException::Retry::FRESH_OUTPUT
                                                                                : FileIOException::Retry::NEVER;
}
} // namespace

template<class Action> void ObjectFile::writing(Action&& action) {
  try {
    action();
  } catch (const FileIOException&) {
    upload.cancel();
    throw;
  } catch (const std::exception& error) {
    upload.cancel();
    throw FileIOException("object output " + name() + ": " + error.what(), retryHint(error));
  }
}

void ObjectFile::append(std::span<const char> bytes) {
  while (!bytes.empty()) {
    auto dest = upload.writable(bytes.size());
    if (dest.empty()) throw FileIOException("object output exceeds the file size limit: " + name());
    auto count = std::min(bytes.size(), dest.size());
    memcpy(dest.data(), bytes.data(), count);
    upload.accept(count);
    bytes = bytes.subspan(count);
  }
}

void ObjectFile::accept(OutputStream& out) {
  std::span<const char> bytes(out.start, out.buffered());
  out.start = out.pos = out.end = nullptr;
  if (usingCursor) append(bytes);
  else upload.accept(bytes.size());
  out.flushedSize = size();
  usingCursor = false;
}

void ObjectFile::flush(OutputStream& out, bool defer, size_t minCapacity) {
  writing([&] {
    accept(out);
    if (defer) return;
    if (minCapacity > writeBufferLimit) {
      throw FileIOException(ErrorKind::RESOURCE_EXHAUSTED, "merge_posting_workspace_limit",
                            "contiguous file buffer exceeds the merge allowance");
    }
    auto preferred = std::max({minCapacity, (size_t)1, std::min(NORMAL_WRITE_BUFFER, writeBufferLimit)});
    auto dest = upload.writable(preferred);
    if (dest.empty()) throw FileIOException("object output exceeds the file size limit: " + name());
    if (dest.size() < minCapacity) {
      if (cursorCapacity < minCapacity) {
        cursor = std::make_unique_for_overwrite<char[]>(minCapacity);
        cursorCapacity = minCapacity;
      }
      usingCursor = true;
      out.start = out.pos = cursor.get();
      out.end = out.start + minCapacity;
    } else {
      out.start = out.pos = (char*)dest.data();
      out.end = out.start + std::min(dest.size(), preferred);
    }
  });
}

void ObjectFile::close(OutputStream& out) {
  writing([&] {
    accept(out);
    hash = upload.seal();
    sealed = true;
    cursor.reset();
    cursorCapacity = 0;
  });
}

void ObjectFile::appendFile(OutputStream& out, RAMFile& in) {
  flush(out, true, 0);
  destructiveAppend(in);
  out.flushedSize = size();
}

void ObjectFile::destructiveAppend(RAMFile& in) {
  writing([&] {
    in.forEachBuffer([&](std::string_view bytes) { append(std::span(bytes)); });
    in.clear();
  });
}

void ObjectFile::finish() {
  if (std::exchange(finishAttempted, true)) throw FileIOException("object output has already been finished");
  if (!sealed) {
    upload.cancel();
    throw FileIOException("object output must be closed before finish");
  }
  try {
    upload.finish();
  } catch (const PublicationOutcomeUnknown&) {
    throw;
  } catch (const ObjectStoreError& error) {
    if (error.kind() != ObjectStoreError::Kind::VERSION_CHANGED && error.kind() != ObjectStoreError::Kind::RETRY_EXHAUSTED) throw;
    throw FileIOException("object output " + name() + ": " + error.what(), retryHint(error));
  }
}

} // namespace luxir
