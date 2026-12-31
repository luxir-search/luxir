// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheOverflow.h"
#include "CacheEngine.h"
#include "luxir/store/ReadScopeBinding.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace luxir::cache {

namespace {
constexpr uint64_t kSharedFileBytes = 16 * 1024 * 1024;  // Small blocks share a file of this size.

uint64_t roundToPage(uint64_t bytes) noexcept {
  static const uint64_t page = (uint64_t)::sysconf(_SC_PAGESIZE);
  return (bytes + page - 1) & ~(page - 1);
}

[[noreturn]] void fail(const char* what, int error) {
  throw std::system_error(error, std::generic_category(), std::string("cache overflow file: ") + what);
}

int openUnlinked(const std::filesystem::path& directory) {
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error) fail("create directory", error.value());
#ifdef O_TMPFILE
  int unnamed = ::open(directory.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
  if (unnamed >= 0) return unnamed;
  if (errno == ENOSPC) fail("open", errno);
#endif
  // The filesystem has no unnamed files.
  std::string path = (directory / ".luxir-overflow-XXXXXX").string();
  int fd = ::mkostemp(path.data(), O_CLOEXEC);
  if (fd < 0) fail("create", errno);
  if (::unlink(path.c_str()) != 0) {
    int unlinkError = errno;
    ::close(fd);
    fail("unlink", unlinkError);
  }
  return fd;
}

// Allocates the file's blocks: writing to a hole of a mapped file on a full disk would be a SIGBUS.
int reserveSpace(int fd, uint64_t bytes) noexcept {
#ifdef __APPLE__
  fstore_t store = {F_ALLOCATEALL, F_PEOFPOSMODE, 0, (off_t)bytes, 0};
  if (::fcntl(fd, F_PREALLOCATE, &store) != 0) return errno;
  return ::ftruncate(fd, (off_t)bytes) == 0 ? 0 : errno;
#else
  int error;
  do { error = ::posix_fallocate(fd, 0, (off_t)bytes); } while (error == EINTR);
  return error;
#endif
}
} // namespace

struct OverflowFiles::File {
  char* base = nullptr;
  uint64_t bytes = 0;
  uint64_t used = 0;  // Under the owner's mutex, and only for the shared file.
  std::shared_ptr<std::atomic<uint64_t>> live;
  ~File() {
    if (!base) return;
    ::munmap(base, bytes);
    live->fetch_sub(bytes, std::memory_order_relaxed);
  }
};

bool OverflowFiles::setDirectory(const std::filesystem::path& path, bool isFallback) {
  if (path.empty()) return false;
  std::lock_guard lock(mutex);
  if (!directory.empty() && (!fallback || isFallback)) return false;
  directory = path;
  fallback = isFallback;
  ready.store(true, std::memory_order_release);
  return true;
}

std::shared_ptr<OverflowFiles::File> OverflowFiles::create(uint64_t bytes, const std::filesystem::path& where) {
  auto file = std::make_shared<File>();
  file->live = live;
  int fd = openUnlinked(where);
  int error = reserveSpace(fd, bytes);
  void* base = MAP_FAILED;
  if (!error) {
    base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) error = errno;
  }
  ::close(fd);  // The mapping keeps the file.
  if (error) fail("allocate", error);
  file->base = (char*)base;
  file->bytes = bytes;
  live->fetch_add(bytes, std::memory_order_relaxed);
  return file;
}

OverflowFiles::Block OverflowFiles::allocate(uint64_t bytes) {
  bytes = roundToPage(bytes);
  if (bytes > kSharedFileBytes / 4) {
    std::filesystem::path where;
    {
      std::lock_guard lock(mutex);
      where = directory;
    }
    auto file = create(bytes, where);
    return {file, file->base};
  }
  std::lock_guard lock(mutex);
  auto file = shared.lock();
  if (!file || bytes > file->bytes - file->used) {
    try {
      file = create(kSharedFileBytes, directory);
    } catch (const std::system_error& e) {
      if (e.code() != std::errc::no_space_on_device) throw;
      file = create(bytes, directory);  // The last free space may still hold this one block.
    }
    shared = file;
  }
  char* data = file->base + file->used;
  file->used += bytes;
  return {file, data};
}

// ---- Engine: overflow reads

// One overflow read. Every op in flight shares it, so an interrupted reader can leave at once: the
// mapping, the source and the context live until the last op has reported.
struct OverflowRead {
  std::shared_ptr<FileState> handle;  // Keeps the engine too; declared first, so it goes last.
  Budget& budget;
  uint64_t queuedBytes = 0;           // Reserved for the source's descriptors of the ops in flight.
  ReadContextPtr context;
  OverflowFiles::Block block;
  std::mutex mutex;
  std::condition_variable done;
  uint32_t inflight = 0;
  std::vector<std::pair<uint64_t, uint32_t>> again;  // Offset and tries of ops that reported EAGAIN.
  std::exception_ptr error;

  OverflowRead(std::shared_ptr<FileState> handle, Budget& budget, ReadContextPtr context)
      : handle(std::move(handle)), budget(budget), context(std::move(context)) {}
  ~OverflowRead() { budget.releaseMeta(queuedBytes); }
};

namespace {
bool transient(const std::exception_ptr& error) noexcept {
  try { std::rethrow_exception(error); }
  catch (const std::system_error& e) { return e.code() == std::errc::resource_unavailable_try_again; }
  catch (...) { return false; }
}
} // namespace

bool Engine::refusedForRoom(const std::exception_ptr& error) const noexcept {
  if (!error || !overflow.enabled()) return false;
  try { std::rethrow_exception(error); }
  catch (const CacheFullError&) { return true; }
  catch (...) { return false; }
}

// Leaves the demand to its overflow read. What it pinned and waited for goes now, so the other reads of
// the request, and other requests, can have the room.
void Engine::overflowLater(LedgerImpl& ledger, Demand& demand) noexcept {
  if (demand.node) {
    SpinGuard lock(ledger.pin.group->mu);
    dropPending(ledger, demand);
  }
  demand.clearDependencies();
  demand.pastCache = true;
}

const char* Engine::findOverflow(LedgerImpl& ledger, const FileImpl& file, uint32_t first, uint32_t last) noexcept {
  if (!overflowLedgers.load(std::memory_order_acquire)) return nullptr;
  uint64_t key = CoverIndex::key(file.pin.id, first);
  std::lock_guard lock(overflowMu);
  auto parentOf = [&](LedgerImpl* child) noexcept {
    SpinGuard guard(protectionMu);  // A ticket's adoption can move the parent's ownership slot.
    return child->parent.get();
  };
  for (LedgerImpl* held = &ledger; held; held = parentOf(held)) {
    if (!held->overflow) continue;
    auto it = held->overflow->upper_bound(key);
    // The nearest starts are looked at. A cover further back costs another read, not a wrong one.
    for (int looked = 0; looked < 16 && it != held->overflow->begin(); ++looked) {
      --it;
      if (it->second.file.get() != &file) break;
      if (it->second.last >= last) return it->second.data + ((uint64_t)(first - it->second.first) << shift);
    }
  }
  return nullptr;
}

OverflowFiles::Block Engine::allocateOverflow(uint64_t bytes, RequestControl* caller) {
  auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(opts.admissionWaitMs);
  if (caller) limit = std::min(limit, caller->stopDeadline());
  for (auto pause = std::chrono::milliseconds(1);; pause = std::min(2 * pause, std::chrono::milliseconds(64))) {
    try {
      return overflow.allocate(bytes);
    } catch (const std::system_error& e) {
      // Another request's overflow, or a merge, gives disk space back when it ends.
      if (e.code() != std::errc::no_space_on_device || std::chrono::steady_clock::now() >= limit) throw;
    }
    if (caller) caller->check();
    std::this_thread::sleep_for(pause);
  }
}

std::shared_ptr<OverflowRead> Engine::readOverflow(const Demand& demand, RequestControl* caller,
                                                   const ReadContextPtr& context) {
  FileImpl& file = *demand.file;
  const uint64_t begin = (uint64_t)demand.first << shift;
  const uint64_t end = std::min(((uint64_t)demand.last + 1) << shift, file.pin.size);
  auto read = std::make_shared<OverflowRead>(demand.handle, budget, context);
  read->block = allocateOverflow(end - begin + kReadViewSlack, caller);
  char* data = read->block.data;
  const uint64_t opBytes = file.maxOpBytes ? file.maxOpBytes : (uint64_t)file.readChunks << shift;
  // The descriptors a source queues are bookkeeping like any fetch's. With no room for them the read
  // goes on with one op at a time, whose few bytes are then the only ones not charged.
  uint32_t concurrency = (uint32_t)std::min<uint64_t>(file.concurrency, (end - begin + opBytes - 1) / opBytes);
  for (; file.queuedBytes; concurrency /= 2) {
    uint64_t bytes = (uint64_t)concurrency * file.queuedBytes;
    if (budget.tryReserveMeta(bytes) || budget.tryOverdraftMeta(bytes)) {
      read->queuedBytes = bytes;
      break;
    }
    if (concurrency == 1) break;
  }
  ReadFrameBinding binding(ReadFrame::independent());
  uint64_t next = begin;
  std::unique_lock lock(read->mutex);
  for (;;) {
    while (!read->error && read->inflight < concurrency && (next < end || !read->again.empty())) {
      uint64_t offset;
      uint32_t tries = 0;
      if (!read->again.empty()) {
        std::tie(offset, tries) = read->again.back();
        read->again.pop_back();
      } else {
        offset = next;
        next = std::min(end, next + opBytes);
      }
      ReadOp op = {offset, std::min(opBytes, end - offset), data + (offset - begin), false, demand.metadata,
                   context.get()};
      ++read->inflight;
      lock.unlock();
      // A source may complete the op before read() returns, on this thread.
      file.source->read(std::span<const ReadOp>(&op, 1),
          [read, offset, tries, retries = opts.transientRetries](size_t, std::exception_ptr error) {
            std::lock_guard guard(read->mutex);
            --read->inflight;
            if (error && tries < retries && transient(error)) {
              try {
                read->again.emplace_back(offset, tries + 1);
                error = nullptr;
              } catch (...) {}
            }
            if (error && !read->error) read->error = std::move(error);
            read->done.notify_one();
          });
      lock.lock();
    }
    if (!read->inflight) break;
    if (!caller) {
      read->done.wait(lock);
    } else {
      read->done.wait_for(lock, std::chrono::milliseconds(32));
      caller->check();  // Ops in flight keep the read: leaving is safe.
    }
  }
  if (read->error) std::rethrow_exception(read->error);
  counters.overflowReads.fetch_add(1, std::memory_order_relaxed);
  counters.overflowBytes.fetch_add(end - begin, std::memory_order_relaxed);
  return read;
}

// Reads the demand's chunks past the cache and keeps them with the ledger, like pins. False when the
// caller's request was interrupted.
bool Engine::serveOverflow(LedgerImpl& ledger, Demand& demand, CacheResult& result, RequestControl* caller,
                           const ReadContextPtr& context) noexcept {
  const uint64_t inBlock = demand.offset - ((uint64_t)demand.first << shift);
  demand.error = nullptr;  // The refusal this read makes good.
  demand.pastCache = false;
  try {
    const char* data = findOverflow(ledger, *demand.file, demand.first, demand.last);
    if (!data) {
      auto read = readOverflow(demand, caller, context);
      data = read->block.data;
      auto fresh = std::make_unique<OverflowViews>();
      fresh->emplace(CoverIndex::key(demand.file->pin.id, demand.first),
                     OverflowView{demand.handle, read->block.file, data, demand.first, demand.last});
      keepOverflow(ledger, std::move(fresh));
    }
    result.view = ReadView(data + inBlock, (size_t)demand.length);
  } catch (const RequestInterrupted&) {
    return false;
  } catch (const std::system_error& e) {
    // The overflow file could not be had. The refusal is the cause, and the disk why it was not avoided.
    if (e.code() == std::errc::no_space_on_device) {
      result.error = std::make_exception_ptr(CacheFullError(
          demand.file->pin.chargeFor(demand.first, demand.last + 1), opts.capacityBytes,
          (uint64_t)std::max<int64_t>(0, budget.charged()), loadingBytes.load(), demand.admission.observedPinned,
          demand.admission.attempts != 0, false, "; no disk space to read it past the cache"));
    } else {
      result.error = std::current_exception();
    }
  } catch (...) {
    result.error = std::current_exception();
  }
  return true;
}

// Moves views to a ledger: a read's own, or a child's at its adoption. Allocates nothing when the
// ledger has views already.
void Engine::keepOverflow(LedgerImpl& ledger, std::unique_ptr<OverflowViews> views) noexcept {
  std::lock_guard lock(overflowMu);
  if (ledger.overflow) {
    ledger.overflow->merge(*views);
  } else {
    ledger.overflow = std::move(views);
    overflowLedgers.fetch_add(1, std::memory_order_release);
  }
}

std::unique_ptr<OverflowViews> Engine::takeOverflow(LedgerImpl& ledger) noexcept {
  if (!overflowLedgers.load(std::memory_order_acquire)) return {};
  std::lock_guard lock(overflowMu);
  if (ledger.overflow) overflowLedgers.fetch_sub(1, std::memory_order_relaxed);
  return std::move(ledger.overflow);
}

} // namespace luxir::cache
