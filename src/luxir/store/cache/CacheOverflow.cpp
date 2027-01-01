// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheOverflow.h"
#include "CacheEngine.h"
#include "luxir/store/ReadScopeBinding.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <optional>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>

namespace luxir::cache {

namespace {
constexpr uint64_t kSmallFileBytes = 1024 * 1024;  // Small blocks share a file of this size.
constexpr auto kIdlePause = std::chrono::seconds(1);  // How long an ended file waits for reuse.
constexpr auto kBrokenPause = std::chrono::seconds(10);

uint64_t roundToPage(uint64_t bytes) noexcept {
  static const uint64_t page = (uint64_t)::sysconf(_SC_PAGESIZE);
  return (bytes + page - 1) & ~(page - 1);
}

int64_t steadyNs() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

[[noreturn]] void fail(const char* what, int error) {
  throw OverflowUnavailable(std::string("cache overflow file: ") + what + ": " + std::generic_category().message(error),
                            error == ENOSPC || error == EDQUOT ? OverflowUnavailable::DISK : OverflowUnavailable::BROKEN);
}

int openUnlinked(const std::filesystem::path& directory) {
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error) fail("create directory", error.value());
#ifdef O_TMPFILE
  int unnamed = ::open(directory.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
  if (unnamed >= 0) return unnamed;
  if (errno == ENOSPC || errno == EDQUOT) fail("open", errno);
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

// The files that ended. Unmapping one frees its blocks, which waits for the disk to finish what it is
// writing of it: seconds, when the disk is busy. So an ended file is first offered to the next reads, and
// one that none took for a while is unmapped by a thread of its own, not by a request. The thread keeps
// this object, so that the cache's destructor does not wait for the disk either.
struct OverflowFiles::Shared : std::enable_shared_from_this<Shared> {
  struct Mapping {
    char* base;
    uint64_t bytes;
    std::chrono::steady_clock::time_point until;
  };
  std::atomic<uint64_t> maxBytes = UINT64_MAX;
  std::atomic<uint64_t> freeBytes = 0;
  std::atomic<uint64_t> held = 0;   // Of blocks somebody holds.
  std::atomic<uint64_t> ended = 0;  // Idle, or being unmapped.
  std::mutex mutex;
  std::condition_variable wake;
  std::vector<Mapping> idle;  // The oldest first.
  bool running = false;
  bool stopping = false;

  void unmap(const Mapping& mapping) noexcept {
    ::munmap(mapping.base, mapping.bytes);
    ended.fetch_sub(mapping.bytes, std::memory_order_relaxed);
  }
  void run() noexcept {
    std::unique_lock lock(mutex);
    for (;;) {
      if (idle.empty()) {
        if (stopping) return;
        wake.wait(lock);
        continue;
      }
      Mapping oldest = idle.front();
      if (!stopping && std::chrono::steady_clock::now() < oldest.until) {
        wake.wait_until(lock, oldest.until);
        continue;
      }
      idle.erase(idle.begin());
      lock.unlock();
      unmap(oldest);
      lock.lock();
    }
  }
  // What a block held. Counted as ended before it stops counting as held: liveBytes() never misses it.
  void end(char* base, uint64_t bytes) noexcept {
    Mapping mapping = {base, bytes, std::chrono::steady_clock::now() + kIdlePause};
    ended.fetch_add(bytes, std::memory_order_relaxed);
    held.fetch_sub(bytes, std::memory_order_relaxed);
    try {
      std::lock_guard lock(mutex);
      if (!stopping) {
        if (!running) {
          std::thread([self = shared_from_this()] { self->run(); }).detach();
          running = true;
        }
        idle.push_back(mapping);
        wake.notify_one();
        return;
      }
    } catch (...) {}
    unmap(mapping);
  }
  // The smallest idle file that holds `bytes` and is not far larger. Its bytes stop counting as ended.
  std::optional<Mapping> reuse(uint64_t bytes) noexcept {
    std::lock_guard lock(mutex);
    auto best = idle.end();
    for (auto it = idle.begin(); it != idle.end(); ++it) {
      if (it->bytes >= bytes && it->bytes <= 2 * bytes && (best == idle.end() || it->bytes < best->bytes)) best = it;
    }
    if (best == idle.end()) return {};
    Mapping found = *best;
    idle.erase(best);
    ended.fetch_sub(found.bytes, std::memory_order_relaxed);
    return found;
  }
  // The limit is on what is held. Ended files that the disk is slow to free may take as much again.
  void hold(uint64_t bytes, bool fresh) {
    uint64_t max = maxBytes.load(std::memory_order_relaxed);
    uint64_t now = held.load(std::memory_order_relaxed);
    do {
      if (bytes > max || now > max - bytes || (fresh && ended.load(std::memory_order_relaxed) > max)) {
        throw OverflowUnavailable("cache overflow files hold " + std::to_string(now) + " of " + std::to_string(max)
            + " bytes (cache.overflow-bytes)", OverflowUnavailable::LIMIT);
      }
    } while (!held.compare_exchange_weak(now, now + bytes, std::memory_order_relaxed));
  }
  void stop() noexcept {
    std::lock_guard lock(mutex);
    stopping = true;
    wake.notify_one();
  }
};

struct OverflowFiles::File {
  std::shared_ptr<Shared> shared;
  char* base = nullptr;
  uint64_t bytes = 0;  // Counted in shared->held.
  uint64_t used = 0;   // Under the owner's mutex, and only for the small blocks' file.
  ~File() {
    if (base) shared->end(base, bytes);
    else shared->held.fetch_sub(bytes, std::memory_order_relaxed);
  }
};

OverflowFiles::OverflowFiles() : shared(std::make_shared<Shared>()) {}
OverflowFiles::~OverflowFiles() { shared->stop(); }

uint64_t OverflowFiles::liveBytes() const noexcept {
  return shared->held.load(std::memory_order_relaxed) + shared->ended.load(std::memory_order_relaxed);
}
uint64_t OverflowFiles::maxBytes() const noexcept { return shared->maxBytes.load(std::memory_order_relaxed); }

bool OverflowFiles::enabled() const noexcept {
  if (!ready.load(std::memory_order_acquire)) return false;
  int64_t until = brokenUntil.load(std::memory_order_relaxed);
  return !until || steadyNs() >= until;
}

std::string OverflowFiles::brokenReason() {
  if (!ready.load(std::memory_order_acquire) || enabled()) return {};
  std::lock_guard lock(mutex);
  return "; not read past the cache: " + broken;
}

bool OverflowFiles::setDirectory(const std::filesystem::path& path, bool isFallback, OverflowLimits limits) {
  if (path.empty() || !limits.maxBytes) return false;
  std::lock_guard lock(mutex);
  if (!directory.empty() && (!fallback || isFallback)) return false;
  directory = path;
  fallback = isFallback;
  shared->maxBytes.store(limits.maxBytes, std::memory_order_relaxed);
  shared->freeBytes.store(limits.freeBytes, std::memory_order_relaxed);
  brokenUntil.store(0, std::memory_order_relaxed);
  ready.store(true, std::memory_order_release);
  return true;
}

// Without the mutex: allocating disk space can take long.
std::shared_ptr<OverflowFiles::File> OverflowFiles::create(uint64_t bytes, const std::filesystem::path& where) {
  auto file = std::make_shared<File>();
  file->shared = shared;
  if (auto idle = shared->reuse(bytes)) {
    try {
      shared->hold(idle->bytes, false);
    } catch (...) {
      shared->held.fetch_add(idle->bytes, std::memory_order_relaxed);
      shared->end(idle->base, idle->bytes);
      throw;
    }
    file->base = idle->base;
    file->bytes = idle->bytes;
    return file;
  }
  shared->hold(bytes, true);
  file->bytes = bytes;  // From here the destructor gives it back.
  int fd = openUnlinked(where);
  int error = 0;
  void* base = MAP_FAILED;
  uint64_t floor = shared->freeBytes.load(std::memory_order_relaxed);
  struct statvfs disk;
  if (floor && ::fstatvfs(fd, &disk) == 0) {
    uint64_t available = (uint64_t)disk.f_bavail * disk.f_frsize;
    if (available < floor || available - floor < bytes) error = ENOSPC;
  }
  if (!error) error = reserveSpace(fd, bytes);
  if (!error) {
    base = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) error = errno;
  }
  ::close(fd);  // The mapping keeps the file.
  if (error) fail("allocate", error);
  file->base = (char*)base;
  return file;
}

OverflowFiles::Block OverflowFiles::allocate(uint64_t bytes, bool own) try {
  bytes = roundToPage(bytes);
  if (bytes > kSmallFileBytes / 4) {
    own = true;
    // Of few sizes, so that the next read can take the file over.
    if (bytes > kSmallFileBytes) bytes = (bytes + kSmallFileBytes - 1) / kSmallFileBytes * kSmallFileBytes;
  }
  std::filesystem::path where;
  auto place = [&](const std::shared_ptr<File>& file) -> Block {  // Under the mutex.
    char* data = file->base + file->used;
    file->used += bytes;
    return {file, data};
  };
  {
    std::shared_ptr<File> file;  // Goes after the lock.
    std::lock_guard lock(mutex);
    where = directory;
    if (!own && (file = small.lock()) && bytes <= file->bytes - file->used) return place(file);
  }
  if (!own) {
    try {
      auto file = create(kSmallFileBytes, where);
      std::lock_guard lock(mutex);
      small = file;  // Threads that got here together each bring one; the last stays.
      return place(file);
    } catch (const OverflowUnavailable& e) {
      if (e.reason == OverflowUnavailable::BROKEN) throw;  // The last free space may still hold this one block.
    }
  }
  auto file = create(bytes, where);
  return {file, file->base};
} catch (const OverflowUnavailable& e) {
  if (e.reason == OverflowUnavailable::BROKEN) {
    std::lock_guard lock(mutex);
    broken = e.what();
    brokenUntil.store(steadyNs() + std::chrono::nanoseconds(kBrokenPause).count(), std::memory_order_relaxed);
  }
  throw;
}

// ---- Engine: overflow reads

// The charge of an overflow read to the request's pin account. The account may end with the request, so
// only the request's demands and ledgers hold the charge: an op that is still in flight, or a source's
// thread that just reported one, does not.
struct OverflowCharge {
  std::shared_ptr<PinAccount> account;
  uint64_t bytes;
  OverflowCharge(const std::shared_ptr<PinAccount>& account, uint64_t bytes) : account(account), bytes(bytes) {
    account->charge(bytes);
  }
  OverflowCharge(const OverflowCharge&) = delete;
  OverflowCharge& operator=(const OverflowCharge&) = delete;
  ~OverflowCharge() { account->release(bytes); }
};

// One op of an overflow read. The source reports to it by reference.
struct OverflowOp {
  enum State : uint8_t { FREE, ISSUED, AGAIN };
  OverflowRead* read = nullptr;
  std::shared_ptr<OverflowRead> keep;  // While issued.
  uint64_t offset = 0;
  uint64_t charge = 0;  // Bookkeeping reserved for what the source queues.
  uint32_t tries = 0;
  State state = FREE;
  void operator()(size_t, std::exception_ptr error) noexcept;
};

// One contiguous read past the cache, for the neighbouring demands of a submission. Its ops go out with
// the file's fetches, and each keeps it, so an interrupted reader can leave at once: the mapping, the
// source and the context live until the last op has reported. What is not constant is under loadMu.
struct OverflowRead {
  std::shared_ptr<FileState> handle;  // Keeps the engine too; declared first, so it goes last.
  Engine& engine;
  ReadContextPtr context;
  OverflowFiles::Block block;
  uint32_t first;
  uint32_t last;
  uint64_t begin;
  uint64_t end;
  uint64_t opBytes;
  bool metadata = false;
  bool kept = false;  // In the ledger's views. Touched by the submission's owner only.
  uint64_t next;
  uint32_t inflight = 0;
  uint32_t again = 0;  // Ops to issue once more.
  std::vector<OverflowOp> ops;
  std::exception_ptr error;
  std::condition_variable done;
  std::shared_ptr<OverflowRead> nextQueued;
  bool queued = false;
  // Expires when no demand waits for it any more: the rest is then not read. Never locked here: what it
  // names goes on the request's thread.
  std::weak_ptr<void> readers;

  OverflowRead(Engine& engine, std::shared_ptr<FileState> handle, ReadContextPtr context)
      : handle(std::move(handle)), engine(engine), context(std::move(context)) {}
  bool hasWork() const noexcept { return !error && (next < end || again); }
  bool complete() const noexcept { return !inflight && !hasWork(); }
};

void OverflowOp::operator()(size_t, std::exception_ptr error) noexcept { read->engine.onOverflow(*this, std::move(error)); }

bool Engine::refusedForRoom(const std::exception_ptr& error) const noexcept {
  if (!error || !overflow.enabled()) return false;
  try { std::rethrow_exception(error); }
  catch (const CacheFullError&) { return true; }
  catch (...) { return false; }
}

// Leaves the demand to an overflow read. What it pinned and waited for goes now, so the other reads of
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

// Allocates the space and queues the read; the caller pumps the file. What it returns counts as a reader. Throws OverflowUnavailable without
// space, and what the pin account throws at its ceiling.
OverflowReader Engine::queueOverflow(LedgerImpl& ledger, const Demand& demand, uint32_t last, bool metadata,
                                     const ReadContextPtr& context) {
  FileImpl& file = *demand.file;
  auto read = std::make_shared<OverflowRead>(*this, demand.handle, context);
  read->first = demand.first;
  read->last = last;
  read->begin = read->next = (uint64_t)demand.first << shift;
  read->end = std::min(((uint64_t)last + 1) << shift, file.pin.size);
  read->opBytes = file.maxOpBytes ? file.maxOpBytes : (uint64_t)file.readChunks << shift;
  read->metadata = metadata;
  uint64_t ops = (read->end - read->begin + read->opBytes - 1) / read->opBytes;
  read->ops = std::vector<OverflowOp>((size_t)std::min<uint64_t>(file.concurrency, ops));
  for (auto& op : read->ops) op.read = read.get();
  struct Reader {
    std::shared_ptr<OverflowRead> read;
    std::shared_ptr<OverflowCharge> charge;
  };
  auto reader = std::make_shared<Reader>(read);
  if (ledger.account) {
    reader->charge = std::make_shared<OverflowCharge>(ledger.account, file.pin.chargeFor(demand.first, last + 1));
  }
  read->block = overflow.allocate(read->end - read->begin + kReadViewSlack, ledger.role != ReadRole::REQUEST);
  std::memset(read->block.data + (read->end - read->begin), 0, kReadViewSlack);
  read->readers = reader;
  OverflowReader waiting = {std::shared_ptr<OverflowRead>(reader, read.get()), reader->charge};
  std::lock_guard lock(file.loadMu);
  queueOverflowLocked(file, read, false);
  return waiting;
}

void Engine::queueOverflowLocked(FileImpl& file, std::shared_ptr<OverflowRead> read, bool front) noexcept {
  read->queued = true;
  OverflowRead* entry = read.get();
  if (front || !file.overflowHead) {
    if (!file.overflowHead) file.overflowTail = entry;
    entry->nextQueued = std::move(file.overflowHead);
    file.overflowHead = std::move(read);
  } else {
    file.overflowTail->nextQueued = std::move(read);
    file.overflowTail = entry;
  }
}

static std::shared_ptr<OverflowRead> popOverflowLocked(FileImpl& file) noexcept {
  auto read = std::move(file.overflowHead);
  file.overflowHead = std::move(read->nextQueued);
  if (!file.overflowHead) file.overflowTail = nullptr;
  read->queued = false;
  return read;
}

// Issues one op, or takes a read out that needs none. Under loadMu, which it drops meanwhile. False when
// bookkeeping has no room for an op and the completion of another will come back here.
bool Engine::pumpOverflow(FileImpl& file, std::unique_lock<std::mutex>& lock) noexcept {
  OverflowRead* read = file.overflowHead.get();
  if (!read->hasWork() || read->readers.expired()) {
    auto gone = popOverflowLocked(file);
    lock.unlock();
    gone.reset();
    lock.lock();
    return true;
  }
  uint64_t charge = file.queuedBytes;
  if (charge && !budget.tryReserveMeta(charge) && !budget.tryOverdraftMeta(charge)) {
    if (file.overflowInflight) return false;
    charge = 0;  // One op at a time goes on without: its few bytes are the only ones not charged.
  }
  auto want = read->again ? OverflowOp::AGAIN : OverflowOp::FREE;
  auto op = std::find_if(read->ops.begin(), read->ops.end(), [&](auto& slot) { return slot.state == want; });
  assert(op != read->ops.end());  // The file's concurrency bounds the ops in flight.
  if (read->again) {
    --read->again;
  } else {
    op->offset = read->next;
    op->tries = 0;
    read->next = std::min(read->end, read->next + read->opBytes);
  }
  op->state = OverflowOp::ISSUED;
  op->charge = charge;
  ++read->inflight;
  ++file.inflight;
  ++file.overflowInflight;
  auto held = popOverflowLocked(file);
  op->keep = held;
  if (read->hasWork()) queueOverflowLocked(file, held, false);  // Behind the other reads.
  ReadOp source = {op->offset, std::min(read->opBytes, read->end - op->offset),
                   read->block.data + (op->offset - read->begin), false, read->metadata, read->context.get()};
  lock.unlock();
  // The source may complete the op before read() returns, on this thread.
  file.source->read(std::span<const ReadOp>(&source, 1), std::ref(*op));
  held.reset();
  lock.lock();
  return true;
}

// Under loadMu, once the source lost the file. The caller destroys what comes back after the lock.
std::shared_ptr<OverflowRead> Engine::expireOverflow(FileImpl& file) noexcept {
  for (OverflowRead* read = file.overflowHead.get(); read; read = read->nextQueued.get()) {
    read->queued = false;
    if (!read->error) read->error = file.expired;
    read->done.notify_all();
  }
  file.overflowTail = nullptr;
  return std::move(file.overflowHead);
}

void Engine::releaseOverflowChain(std::shared_ptr<OverflowRead> chain) noexcept {
  while (chain) chain = std::shared_ptr<OverflowRead>(std::move(chain->nextQueued));
}

void Engine::onOverflow(OverflowOp& op, std::exception_ptr error) noexcept {
  ReadFrameBinding binding(ReadFrame::independent());
  std::shared_ptr<FileState> keep = op.read->handle;
  FileImpl& file = static_cast<FileImpl&>(*keep);
  budget.releaseMeta(std::exchange(op.charge, 0));
  Failure failure = error ? classify(error) : Failure::OTHER;
  std::shared_ptr<OverflowRead> read;  // Goes after the lock, before the file.
  {
    std::lock_guard<std::mutex> lock(file.loadMu);
    read = std::move(op.keep);
    --file.inflight;
    --file.overflowInflight;
    --read->inflight;
    file.hold = false;
    op.state = OverflowOp::FREE;
    if (error) {
      if (failure == Failure::EXPIRED && !file.expired) file.expired = error;
      if (failure == Failure::TRANSIENT && !file.expired && !read->error && op.tries < opts.transientRetries) {
        ++op.tries;
        op.state = OverflowOp::AGAIN;
        ++read->again;
        counters.fetchRetries.fetch_add(1, std::memory_order_relaxed);
        if (!read->queued) queueOverflowLocked(file, read, true);
        file.hold = file.inflight != 0;  // With ops in flight, the next completion reissues it.
      } else if (!read->error) {
        read->error = file.expired ? file.expired : error;
      }
    }
    if (read->complete()) {
      if (!read->error) {
        counters.overflowReads.fetch_add(1, std::memory_order_relaxed);
        counters.overflowBytes.fetch_add(read->end - read->begin, std::memory_order_relaxed);
      }
      read->done.notify_all();
    }
  }
  pump(file);
}

// Starts the overflow reads of a submission together, so that they wait for the source once and not one
// after another. Neighbours share a read. A demand whose read cannot start gets its error, or with `retry`
// goes back to the cache: it is in the returned list, and waits for room as it would without a directory.
std::vector<Demand*> Engine::startOverflow(LedgerImpl& ledger, std::span<Demand> demands, bool retry,
                                           RequestControl* caller, const ReadContextPtr& context) {
  std::vector<Demand*> waiting, starting;
  for (Demand& demand : demands) {
    if (!demand.pastCache || demand.overflowRead.read || demand.error) continue;
    demand.overflowData = findOverflow(ledger, *demand.file, demand.first, demand.last);
    if (!demand.overflowData) starting.push_back(&demand);
  }
  std::sort(starting.begin(), starting.end(), [](const Demand* a, const Demand* b) {
    return a->file != b->file ? std::less<FileImpl*>()(a->file, b->file) : a->first < b->first;
  });
  auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(opts.admissionWaitMs);
  if (caller) limit = std::min(limit, caller->stopDeadline());
  auto start = [&](std::span<Demand*> group, uint32_t last) {
    bool metadata = std::any_of(group.begin(), group.end(), [](Demand* d) { return d->metadata; });
    auto read = queueOverflow(ledger, *group[0], last, metadata, context);
    for (Demand* demand : group) demand->overflowRead = read;
    pump(*group[0]->file);
  };
  auto startOne = [&](Demand& demand) {
    Demand* one = &demand;
    for (auto pause = std::chrono::milliseconds(1);; pause = std::min(2 * pause, std::chrono::milliseconds(64))) {
      try {
        return start({&one, 1}, demand.last);
      } catch (const OverflowUnavailable& e) {
        if (!demand.exceedsRoom) {
          if (!retry) return refuseOverflow(demand, e);
          waiting.push_back(&demand);
          demand.pastCache = false;
          return;
        }
        // The cache can never take it, but the overflow reads of other requests end.
        uint64_t bytes = demand.file->pin.chargeFor(demand.first, demand.last + 1);
        if (e.reason != OverflowUnavailable::LIMIT || bytes > overflow.maxBytes() || std::chrono::steady_clock::now() >= limit) {
          return refuseOverflow(demand, e);
        }
      } catch (...) {
        demand.error = std::current_exception();
        return;
      }
      if (caller) caller->check();
      std::this_thread::sleep_for(pause);
    }
  };
  for (size_t begin = 0; begin < starting.size();) {
    FileImpl& file = *starting[begin]->file;
    uint32_t last = starting[begin]->last;
    size_t end = begin + 1;
    for (; end < starting.size() && starting[end]->file == &file
           && starting[end]->first <= (uint64_t)last + 1 + file.gapChunks; ++end) {
      last = std::max(last, starting[end]->last);
    }
    auto group = std::span(starting).subspan(begin, end - begin);
    begin = end;
    if (group.size() > 1) {
      try {
        start(group, last);
        continue;
      } catch (...) {}  // Less than all of them may still fit, in the space or under the pin ceiling.
    }
    for (Demand* demand : group) startOne(*demand);
  }
  return waiting;
}

// The refusal of the cache is the cause, and the scratch space why it was not avoided.
void Engine::refuseOverflow(Demand& demand, const OverflowUnavailable& reason) noexcept {
  try {
    demand.error = std::make_exception_ptr(CacheFullError(
        demand.file->pin.chargeFor(demand.first, demand.last + 1), opts.capacityBytes,
        (uint64_t)std::max<int64_t>(0, budget.charged()), loadingBytes.load(), demand.admission.observedPinned,
        demand.admission.attempts != 0, false, std::string("; not read past the cache: ") + reason.what()));
  } catch (...) {
    demand.error = std::current_exception();
  }
}

// Waits for the demand's overflow read and keeps it with the ledger, like pins. False when the caller's
// request was interrupted.
bool Engine::serveOverflow(LedgerImpl& ledger, Demand& demand, CacheResult& result, RequestControl* caller,
                           const ReadContextPtr& context) noexcept {
  demand.pastCache = true;
  try {
    // Refused only when it settled, or before it was planned.
    if (!demand.overflowData && !demand.overflowRead.read && !demand.error) {
      startOverflow(ledger, {&demand, 1}, false, caller, context);
    }
    if (demand.error) std::rethrow_exception(std::exchange(demand.error, nullptr));
    const char* data = demand.overflowData;
    if (!data) {
      OverflowRead& read = *demand.overflowRead.read;
      std::unique_lock lock(demand.file->loadMu);
      while (!read.complete()) {
        if (!caller) {
          read.done.wait(lock);
        } else {
          read.done.wait_for(lock, std::chrono::milliseconds(32));
          caller->check();  // Ops in flight keep the read: leaving is safe.
        }
      }
      if (read.error) std::rethrow_exception(read.error);
      lock.unlock();
      if (!read.kept) {
        auto fresh = std::make_unique<OverflowViews>();
        fresh->emplace(CoverIndex::key(demand.file->pin.id, read.first),
                       OverflowView{read.handle, read.block.file, demand.overflowRead.charge, read.block.data,
                                    read.first, read.last});
        keepOverflow(ledger, std::move(fresh));
        read.kept = true;
      }
      data = read.block.data + ((uint64_t)(demand.first - read.first) << shift);
    }
    result.view = ReadView(data + (demand.offset - ((uint64_t)demand.first << shift)), (size_t)demand.length);
  } catch (const RequestInterrupted&) {
    return false;
  } catch (...) {
    result.error = std::current_exception();
  }
  demand.pastCache = false;
  demand.overflowRead = {};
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
