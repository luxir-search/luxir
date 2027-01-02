// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReferenceCacheCore.h"
#include "luxir/store/FetchOutcome.h"
#include "luxir/store/ReadScopeBinding.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <list>
#include <map>
#include <memory_resource>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

namespace luxir::test {
namespace {
using namespace cache;
using Clock = std::chrono::steady_clock;

// The counters and allocator adapter are the accounting machinery, outside the cache arena.
struct Budget {
  uint64_t limit;
  std::atomic<uint64_t> used = 0;
  std::atomic<uint64_t> loading = 0;
  std::atomic<uint64_t> pinned = 0;
  explicit Budget(uint64_t limit) : limit(limit) {}
  [[noreturn]] void fail(uint64_t bytes) const {
    throw std::runtime_error("cache resource exhausted: needed=" + std::to_string(bytes)
        + " budget=" + std::to_string(limit) + " loading=" + std::to_string(loading.load())
        + " pinned_observed=" + std::to_string(pinned.load()));
  }
  void reserve(uint64_t bytes) {
    auto value = used.load();
    do { if (value > limit || bytes > limit - value) fail(bytes); }
    while (!used.compare_exchange_weak(value, value + bytes));
  }
};

class Resource final : public std::pmr::memory_resource {
public:
  std::shared_ptr<Budget> budget;
  std::shared_ptr<AllocationAccount> account;
private:
  void* do_allocate(size_t bytes, size_t alignment) override {
    reserve(bytes);
    try { return ::operator new(bytes, (std::align_val_t)alignment); }
    catch (...) { release(bytes); throw; }
  }
  void do_deallocate(void* pointer, size_t bytes, size_t alignment) override {
    ::operator delete(pointer, (std::align_val_t)alignment);
    release(bytes);
  }
  bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
public:
  Resource(std::shared_ptr<Budget> budget, std::shared_ptr<AllocationAccount> account)
      : budget(std::move(budget)), account(std::move(account)) {}
  void reserve(uint64_t bytes) {
    budget->reserve(bytes);
    if (!account->tryReserve(bytes)) { budget->used.fetch_sub(bytes); budget->fail(bytes); }
  }
  void release(uint64_t bytes) noexcept { account->release(bytes); budget->used.fetch_sub(bytes); }
};

// Control blocks retain their allocator through their own deallocation, including weak registry entries.
template<class T> struct Allocator {
  using value_type = T;
  std::shared_ptr<Resource> resource;
  explicit Allocator(std::shared_ptr<Resource> resource) : resource(std::move(resource)) {}
  template<class U> Allocator(const Allocator<U>& other) : resource(other.resource) {}
  T* allocate(size_t count) {
    if (count > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    return (T*)resource->allocate(count * sizeof(T), alignof(T));
  }
  void deallocate(T* pointer, size_t count) noexcept { resource->deallocate(pointer, count * sizeof(T), alignof(T)); }
  template<class U> bool operator==(const Allocator<U>& other) const { return resource == other.resource; }
};

template<class T, class... Args>
std::shared_ptr<T> allocated(const std::shared_ptr<Resource>& resource, Args&&... args) {
  return std::allocate_shared<T>(Allocator<T>(resource), std::forward<Args>(args)...);
}

struct Charge {
  std::shared_ptr<Resource> resource;
  uint64_t bytes = 0;
  bool loading = false;
  Charge() = default;
  Charge(std::shared_ptr<Resource> resource, uint64_t bytes) : resource(std::move(resource)), bytes(bytes), loading(true) {
    this->resource->reserve(bytes);
    this->resource->budget->loading.fetch_add(bytes);
  }
  Charge(const Charge&) = delete;
  Charge& operator=(const Charge&) = delete;
  Charge(Charge&& other) noexcept { *this = std::move(other); }
  Charge& operator=(Charge&& other) noexcept {
    reset();
    resource = std::move(other.resource);
    bytes = std::exchange(other.bytes, 0);
    loading = std::exchange(other.loading, false);
    return *this;
  }
  void resident() noexcept { if (loading) resource->budget->loading.fetch_sub(bytes); loading = false; }
  void reset() noexcept {
    if (!bytes) return;
    resident();
    resource->release(std::exchange(bytes, 0));
  }
  ~Charge() { reset(); }
};

struct State;
struct File;
struct RefLedger;
struct Fetch;
struct Batch;
using FetchList = std::pmr::list<std::shared_ptr<Fetch>>;
using BatchList = std::pmr::list<std::shared_ptr<Batch>>;
using Key = std::pair<File*, size_t>;
struct KeyLess {
  bool operator()(const Key& a, const Key& b) const noexcept {
    return a.first == b.first ? a.second < b.second : std::less<File*>()(a.first, b.first);
  }
};

struct Account {
  std::shared_ptr<PinAccount> hook;
  std::pmr::map<Key, size_t, KeyLess> coverage;
  Account(std::shared_ptr<PinAccount> hook, Resource* resource) : hook(std::move(hook)), coverage(resource) {}
};

struct RefLedger final : Ledger, std::enable_shared_from_this<RefLedger> {
  std::shared_ptr<State> owner;
  std::shared_ptr<Account> account;
  std::shared_ptr<RefLedger> parent;  // Active children borrow committed coverage and retain its owner.
  size_t borrowers = 0;  // Children must finish before this ledger is adopted or released.
  ReadRole role;
  std::pmr::map<Key, std::shared_ptr<File>, KeyLess> pins;
  std::shared_ptr<RefLedger> children;  // Intrusive ownership links are prepared at ledger construction.
  std::shared_ptr<RefLedger> next;
  bool closed = false;
  bool adopted = false;
  RefLedger(std::shared_ptr<State> owner, std::shared_ptr<Account> account, ReadRole role, Resource* resource,
            std::shared_ptr<RefLedger> parent = {})
      : owner(std::move(owner)), account(std::move(account)), parent(std::move(parent)), role(role), pins(resource) {}
  ~RefLedger() override;
  bool contains(Key key) const {
    if (pins.contains(key)) return true;
    for (auto child = children.get(); child; child = child->next.get()) if (child->contains(key)) return true;
    return parent && parent->contains(key);
  }
};

enum class Residency { ABSENT, LOADING, RESIDENT };
struct Chunk {
  Residency status = Residency::ABSENT;
  Charge charge;
  std::shared_ptr<Fetch> fetch;
  size_t pins = 0;
  size_t pending = 0;  // Extents protected by an owner before it pins the complete slot.
};

struct File final : FileState, std::enable_shared_from_this<File> {
  std::shared_ptr<State> owner;
  std::shared_ptr<Resource> resource;
  std::shared_ptr<ReadSource> source;
  ReadSource::Shape shape;  // Captured at open before publishing the file to the worker.
  uint64_t size;
  uint64_t chunkBytes;
  uint64_t mappedBytes;
  char* base = nullptr;
  std::pmr::vector<Chunk> chunks;
  std::exception_ptr expired;
  uint32_t inflight = 0;
  File(std::shared_ptr<State> owner, std::shared_ptr<Resource> resource,
       std::shared_ptr<ReadSource> source, ReadSource::Shape shape, uint64_t size, uint64_t chunkBytes)
      : owner(std::move(owner)), resource(std::move(resource)), source(std::move(source)), shape(shape), size(size),
        chunkBytes(chunkBytes), mappedBytes(0), chunks(this->resource.get()) {
    if (size > SIZE_MAX || size > SIZE_MAX - (chunkBytes - 1)) throw std::out_of_range("cache image size overflow");
    mappedBytes = (size + chunkBytes - 1) / chunkBytes * chunkBytes;
    chunks.resize((size_t)(mappedBytes / chunkBytes));
    if (!mappedBytes) return;
    void* mapping = ::mmap(nullptr, (size_t)mappedBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "reference cache reservation");
    base = (char*)mapping;
  }
  ~File() override { if (mappedBytes) ::munmap(base, (size_t)mappedBytes); }
  std::pair<size_t, size_t> chunkRange(ReadExtent extent) const {
    return {(size_t)(extent.offset() / chunkBytes), (size_t)((extent.offset() + extent.protectedLength() - 1) / chunkBytes)};
  }
};

struct Fetch {
  enum class Phase { QUEUED, RUNNING, DONE };
  std::shared_ptr<File> file;
  size_t chunk;
  Charge charge;
  std::shared_ptr<FetchOutcome> outcome;
  FetchList::iterator position;
  uint64_t completed = 0;
  unsigned retries = 0;
  Phase phase = Phase::QUEUED;
  bool advisory = true;  // Until a required slot plans it; its next op says so.
  bool metadata = false;
  ReadContextPtr context;  // The starter's, or the first required slot's to join it as unissued advice.
  Clock::time_point due;
  Fetch(std::shared_ptr<File> file, size_t chunk, const std::shared_ptr<Resource>& root)
      : file(std::move(file)), chunk(chunk), charge(this->file->resource, this->file->chunkBytes),
        outcome(allocated<FetchOutcome>(root)) {}
};

struct Demand {
  std::shared_ptr<File> file;
  ReadExtent extent;
  std::pmr::vector<std::shared_ptr<FetchOutcome>> dependencies;
  bool protectedExtent = false;

  Demand(const CacheRead& read, Resource* resource)
      : file(std::dynamic_pointer_cast<File>(read.file)), extent(read.extent), dependencies(resource) {}
  void protect() noexcept {
    if (!extent.length()) return;
    auto [first, last] = file->chunkRange(extent);
    for (size_t i = first; i <= last; ++i) ++file->chunks[i].pending;
    protectedExtent = true;
  }
  void drop() noexcept {
    if (!protectedExtent) return;
    auto [first, last] = file->chunkRange(extent);
    for (size_t i = first; i <= last; ++i) --file->chunks[i].pending;
    protectedExtent = false;
  }
};

struct Submission final : CacheSubmission {
  State& state;  // Kept alive by the owner's active ledger.
  RefLedger& ledger;
  std::pmr::vector<Demand> demands;
  size_t pending = 0;  // Slots whose owner still needs to finish.

  Submission(RefLedger& ledger, std::span<const CacheRead> required);
  void finish(size_t slot, CacheResult& result, RequestControl* caller) override;
  void dropPending() noexcept override;
  void discard() noexcept override;
};

struct Batch : std::enable_shared_from_this<Batch> {
  struct Completion {
    Batch* batch;
    void operator()(size_t op, std::exception_ptr error) noexcept;
  };
  struct Job {
    std::shared_ptr<Fetch> fetch;
    bool done = false;
  };
  std::shared_ptr<State> owner;
  Completion completion;
  std::pmr::vector<Job> jobs;
  std::pmr::vector<ReadOp> ops;
  BatchList::iterator position;
  size_t remaining = 0;
  Batch(std::shared_ptr<State> owner, Resource* resource)
      : owner(std::move(owner)), completion{this}, jobs(resource), ops(resource) {}
};

struct IdentityHash {
  size_t operator()(const ReadIdentity* key) const noexcept { return ReadIdentityHash()(*key); }
};
struct IdentityEqual {
  bool operator()(const ReadIdentity* a, const ReadIdentity* b) const noexcept { return *a == *b; }
};
struct FileEntry {
  std::shared_ptr<ReadSource> source;  // Keeps the immutable identity used by the registry key alive.
  std::weak_ptr<File> file;
};

struct State : std::enable_shared_from_this<State> {
  std::shared_ptr<Resource> root;
  uint64_t chunkBytes;
  std::mutex mutex;
  std::condition_variable changed;
  std::pmr::unordered_map<const ReadIdentity*, FileEntry, IdentityHash, IdentityEqual> files;
  std::pmr::unordered_map<PinAccount*, std::weak_ptr<Account>> accounts;
  FetchList fetches;
  BatchList batches;
  std::thread worker;
  std::atomic<size_t> liveSubmissions = 0;  // Test inspection across owner lifetimes.
  bool closing = false;
  bool issuing = false;  // Source entry can outlive inline publication. Under mutex.

  State(std::shared_ptr<Resource> root, uint64_t chunkBytes)
      : root(std::move(root)), chunkBytes(chunkBytes), files(this->root.get()), accounts(this->root.get()),
        fetches(this->root.get()), batches(this->root.get()) {}
  void check(const RefLedger& ledger) const {
    if (ledger.owner.get() != this || ledger.closed || ledger.adopted) throw std::logic_error("inactive or foreign ledger");
  }
  void check(const File& file, ReadExtent extent) const {
    if (file.owner.get() != this || file.size != extent.fileSize()) throw std::out_of_range("foreign file or mismatched extent size");
  }
  bool resident(const File& file, ReadExtent extent) const {
    if (!extent.length()) return true;
    auto [first, last] = file.chunkRange(extent);
    for (size_t i = first; i <= last; ++i) if (file.chunks[i].status != Residency::RESIDENT) return false;
    return true;
  }
  ReadView pin(RefLedger& ledger, const std::shared_ptr<File>& file, ReadExtent extent);
  void dropPin(RefLedger& ledger, Key key) noexcept;
  void releaseLocked(RefLedger& ledger) noexcept;
  void release(RefLedger& ledger) noexcept {
    std::shared_ptr<RefLedger> parent;
    {
      std::lock_guard lock(mutex);
      releaseLocked(ledger);
      parent = std::move(ledger.parent);
      if (parent) --parent->borrowers;
    }
    // Dropping the last parent handle can release that ledger; do it outside the mutex.
  }
  void prune(RefLedger& round, const RefLedger& parent) noexcept;
  void plan(const std::shared_ptr<File>& file, ReadExtent extent, Demand* demand, RequestControl* caller, bool metadata, const ReadContextPtr& context);
  void fail(Fetch& fetch) noexcept;
  void finish(const std::shared_ptr<Batch>& batch, size_t op, std::exception_ptr error) noexcept;
  std::shared_ptr<Batch> batch(const std::shared_ptr<Fetch>& first);
  void run() noexcept;
  void close() noexcept {
    bool active;
    {
      std::lock_guard lock(mutex);
      closing = true;
      active = issuing || !fetches.empty() || !batches.empty();
      changed.notify_all();
    }
    if (!worker.joinable()) return;
    if (active || worker.get_id() == std::this_thread::get_id()) worker.detach();
    else worker.join();
  }
};

RefLedger::~RefLedger() { if (!closed && !adopted) owner->release(*this); }

Submission::Submission(RefLedger& ledger, std::span<const CacheRead> required)
    : state(*ledger.owner), ledger(ledger), demands(state.root.get()) {
  demands.reserve(required.size());
  for (const auto& read : required) demands.emplace_back(read, state.root.get());
  state.liveSubmissions.fetch_add(1, std::memory_order_relaxed);
}

void Submission::finish(size_t slot, CacheResult& result, RequestControl* caller) {
  auto& demand = demands[slot];
  if (demand.dependencies.empty()) return;
  for (const auto& dependency : demand.dependencies) {
    auto error = dependency->wait(caller);
    if (!result.error) result.error = std::move(error);
  }
  if (caller) caller->check();
  {
    std::lock_guard lock(state.mutex);
    if (!result.error) {
      try { result.view = state.pin(ledger, demand.file, demand.extent); }
      catch (...) { result.error = std::current_exception(); }
    }
    demand.drop();
  }
  decltype(demand.dependencies)(state.root.get()).swap(demand.dependencies);
  --pending;
}

void Submission::dropPending() noexcept {
  if (pending) {
    std::lock_guard lock(state.mutex);
    for (auto& demand : demands) demand.drop();
    pending = 0;
  }
}

void Submission::discard() noexcept {
  dropPending();
  State& owner = state;
  auto& resource = *owner.root;
  this->~Submission();
  resource.deallocate(this, sizeof(Submission), alignof(Submission));
  owner.liveSubmissions.fetch_sub(1, std::memory_order_relaxed);
}

ReadView State::pin(RefLedger& ledger, const std::shared_ptr<File>& file, ReadExtent extent) {
  if (!extent.length()) return {};
  auto [first, last] = file->chunkRange(extent);
  decltype(ledger.pins) additions(root.get());
  decltype(ledger.account->coverage) coverage(root.get());
  uint64_t charge = 0;
  for (size_t i = first; i <= last; ++i) {
    Key key = {file.get(), i};
    if (ledger.contains(key)) continue;
    additions.emplace(key, file);
    if (!ledger.account->coverage.contains(key)) {
      coverage.emplace(key, 0);
      charge += chunkBytes;
    }
  }
  // All allocations precede entitlement charging; publication after charge cannot fail.
  if (charge) ledger.account->hook->charge(charge);
  ledger.account->coverage.merge(coverage);
  for (const auto& [key, ignored] : additions) {
    ++ledger.account->coverage.find(key)->second;
    if (!file->chunks[key.second].pins++) root->budget->pinned.fetch_add(chunkBytes);
  }
  ledger.pins.merge(additions);
  return {file->base + extent.offset(), (size_t)extent.length()};
}

void State::dropPin(RefLedger& ledger, Key key) noexcept {
  auto found = ledger.account->coverage.find(key);
  assert(found != ledger.account->coverage.end() && found->second);
  if (!--found->second) {
    ledger.account->hook->release(chunkBytes);
    ledger.account->coverage.erase(found);
  }
  assert(key.first->chunks[key.second].pins);
  if (!--key.first->chunks[key.second].pins) root->budget->pinned.fetch_sub(chunkBytes);
}

void State::releaseLocked(RefLedger& ledger) noexcept {
  if (ledger.closed) return;
  assert(!ledger.borrowers);
  for (const auto& [key, ignored] : ledger.pins) dropPin(ledger, key);
  ledger.pins.clear();
  while (ledger.children) {
    auto child = std::move(ledger.children);
    ledger.children = std::move(child->next);
    releaseLocked(*child);
  }
  ledger.closed = true;
}

void State::prune(RefLedger& round, const RefLedger& parent) noexcept {
  for (auto it = round.pins.begin(); it != round.pins.end();) {
    if (parent.contains(it->first)) { dropPin(round, it->first); it = round.pins.erase(it); }
    else ++it;
  }
  auto link = &round.children;
  while (*link) {
    auto& child = **link;
    prune(child, parent);
    if (child.pins.empty() && !child.children) {
      auto empty = std::move(*link);
      *link = std::move(empty->next);
      empty->closed = true;
    } else link = &child.next;
  }
}

void State::plan(const std::shared_ptr<File>& file, ReadExtent extent, Demand* demand, RequestControl* caller, bool metadata,
                 const ReadContextPtr& context) {
  if (!extent.length()) return;
  auto [first, last] = file->chunkRange(extent);
  auto serve = [&](Fetch& fetch, bool started) noexcept {
    if (started || (demand && fetch.advisory && !fetch.completed && fetch.phase == Fetch::Phase::QUEUED)) {
      fetch.context = context;
    }
    if (demand) fetch.advisory = false;
    if (metadata) fetch.metadata = true;
  };
  FetchList prepared(root.get());
  try {
    for (size_t i = first; i <= last; ++i) {
      if (caller) caller->check();
      auto& chunk = file->chunks[i];
      if (chunk.status == Residency::RESIDENT) continue;
      auto fetch = chunk.fetch;
      bool started = !fetch;
      if (started) {
        if (file->expired) std::rethrow_exception(file->expired);
        fetch = allocated<Fetch>(file->resource, file, i, root);
        prepared.push_back(fetch);
      }
      serve(*fetch, started);
      if (demand) demand->dependencies.push_back(fetch->outcome);
    }
  } catch (...) {
    // Roll back the private fills, keeping published joins for explicit wait.
    if (demand) {
      auto& deps = demand->dependencies;
      auto keep = deps.begin();
      auto own = prepared.begin();
      for (auto it = deps.begin(); it != deps.end(); ++it) {
        if (own != prepared.end() && *it == (*own)->outcome) {
          ++own;
        } else {
          if (keep != it) *keep = std::move(*it);
          ++keep;
        }
      }
      deps.erase(keep, deps.end());
    }
    throw;
  }
  // The whole plan rolls back on reservation/allocation failure before any chunk is published.
  for (auto it = prepared.begin(); it != prepared.end(); ++it) {
    auto& fetch = **it;
    fetch.position = it;
    auto& chunk = file->chunks[fetch.chunk];
    chunk.status = Residency::LOADING;
    chunk.fetch = *it;
  }
  fetches.splice(fetches.end(), prepared);
}

void State::fail(Fetch& fetch) noexcept {
  auto& file = *fetch.file;
  auto& chunk = file.chunks[fetch.chunk];
  assert(chunk.pins == 0);
  // A failed fill is never published; discard its private pages before returning their charge.
  if (::madvise(file.base + fetch.chunk * chunkBytes, (size_t)chunkBytes, MADV_DONTNEED) == 0) fetch.charge.reset();
  else {
    fetch.charge.resident();
    chunk.charge = std::move(fetch.charge);  // Failed discard must not release still allocated bytes.
  }
  chunk.status = Residency::ABSENT;
  chunk.fetch.reset();
  fetch.phase = Fetch::Phase::DONE;
}

static bool expired(std::exception_ptr error) noexcept {
  if (!error) return false;
  try { std::rethrow_exception(error); }
  catch (const ReadExpiredError&) { return true; }
  catch (...) { return false; }
}

static bool transient(std::exception_ptr error) noexcept {
  if (!error) return false;
  try { std::rethrow_exception(error); }
  catch (const ReadExpiredError&) { return false; }
  catch (const std::system_error& error) {
    return error.code() == std::errc::resource_unavailable_try_again;
  } catch (...) { return false; }
}

void State::finish(const std::shared_ptr<Batch>& batch, size_t op, std::exception_ptr error) noexcept {
  std::shared_ptr<FetchOutcome> outcome;
  std::exception_ptr expiry;
  std::exception_ptr displaced;
  bool proof = expired(error);
  bool retryable = transient(error);
  FetchList cancelled(root.get());
  {
    std::lock_guard lock(mutex);
    if (op >= batch->jobs.size() || batch->jobs[op].done) std::terminate();
    auto& job = batch->jobs[op];
    job.done = true;
    auto& fetch = *job.fetch;
    auto& file = *fetch.file;
    --file.inflight;
    if (!file.expired && proof) file.expired = error;
    expiry = file.expired;
    if (retryable && !expiry && fetch.retries < 3) {
      ++fetch.retries;
      fetch.due = Clock::now() + std::chrono::milliseconds(2);
      fetch.phase = Fetch::Phase::QUEUED;
    } else if (error) {
      if (expiry && (proof || retryable)) displaced = std::exchange(error, expiry);
      fail(fetch);
      outcome = fetch.outcome;
      fetches.erase(fetch.position);
    }
    else {
      fetch.completed += batch->ops[op].length;
      uint64_t length = std::min(chunkBytes, file.size - fetch.chunk * chunkBytes);
      if (fetch.completed < length) fetch.phase = Fetch::Phase::QUEUED;
      else {
        auto& chunk = file.chunks[fetch.chunk];
        chunk.status = Residency::RESIDENT;
        chunk.charge = std::move(fetch.charge);
        chunk.charge.resident();
        chunk.fetch.reset();
        fetch.phase = Fetch::Phase::DONE;
        outcome = fetch.outcome;
        fetches.erase(fetch.position);
      }
    }
    if (expiry) {
      for (auto it = fetches.begin(); it != fetches.end();) {
        auto current = it++;
        auto& pending = **current;
        if (pending.file.get() == &file && pending.phase == Fetch::Phase::QUEUED) {
          fail(pending);
          cancelled.splice(cancelled.end(), fetches, current);
        }
      }
    }
    if (!--batch->remaining) batches.erase(batch->position);
    changed.notify_all();
  }
  if (outcome) outcome->publish(std::move(error));
  for (auto& fetch : cancelled) fetch->outcome->publish(expiry);
}

void Batch::Completion::operator()(size_t op, std::exception_ptr error) noexcept {
  ReadFrameBinding binding(ReadFrame::independent());
  auto keep = batch->shared_from_this();
  keep->owner->finish(keep, op, error);
}

std::shared_ptr<Batch> State::batch(const std::shared_ptr<Fetch>& first) {
  auto file = first->file;
  auto shape = file->shape;
  auto result = allocated<Batch>(root, shared_from_this(), root.get());
  auto now = Clock::now();
  size_t available = shape.concurrency - file->inflight;
  for (auto& fetch : fetches) {
    if (!available) break;
    if (fetch->file != file || fetch->phase != Fetch::Phase::QUEUED || fetch->due > now) continue;
    uint64_t offset = fetch->chunk * chunkBytes + fetch->completed;
    uint64_t length = std::min(chunkBytes - fetch->completed, file->size - offset);
    if (shape.maxBytes) length = std::min(length, shape.maxBytes);
    result->jobs.push_back({fetch});
    result->ops.push_back({offset, length, file->base + offset, fetch->advisory, fetch->metadata, fetch->context.get()});
    --available;
  }
  result->position = batches.insert(batches.end(), result);
  result->remaining = result->jobs.size();
  for (auto& job : result->jobs) { job.fetch->phase = Fetch::Phase::RUNNING; ++file->inflight; }
  return result;
}

void State::run() noexcept {
  std::unique_lock lock(mutex);
  for (;;) {
    if (closing && fetches.empty() && batches.empty()) return;
    std::shared_ptr<Fetch> first;
    auto wake = Clock::time_point::max();
    auto now = Clock::now();
    for (auto& fetch : fetches) {
      if (fetch->phase != Fetch::Phase::QUEUED || fetch->file->inflight >= fetch->file->shape.concurrency) continue;
      if (fetch->due <= now) { first = fetch; break; }
      wake = std::min(wake, fetch->due);
    }
    if (!first) {
      if (wake == Clock::time_point::max()) changed.wait(lock);
      else changed.wait_until(lock, wake);
      continue;
    }
    std::shared_ptr<Batch> work;
    try { work = batch(first); }
    catch (...) {
      auto error = std::current_exception();
      fail(*first);
      fetches.erase(first->position);
      lock.unlock();
      first->outcome->publish(std::move(error));
      lock.lock();
      continue;
    }
    issuing = true;
    lock.unlock();
    // reference_wrapper makes this callback allocation-free and keeps source work outside the mutex.
    {
      ReadFrameBinding binding(ReadFrame::independent());
      first->file->source->read(work->ops, std::ref(work->completion));
    }
    work.reset();
    first.reset();
    lock.lock();
    issuing = false;
  }
}

class ReferenceCore final : public CacheCore {
  std::shared_ptr<State> state;
public:
  explicit ReferenceCore(std::shared_ptr<State> state) : state(std::move(state)) {}
  ~ReferenceCore() override { state->close(); }
  std::vector<ReferenceChunk> residentChunks() {
    std::vector<ReferenceChunk> result;
    std::lock_guard lock(state->mutex);
    for (const auto& [identity, entry] : state->files) {
      auto file = entry.file.lock();
      if (!file) continue;
      for (size_t i = 0; i < file->chunks.size(); ++i) {
        const auto& chunk = file->chunks[i];
        if (chunk.status != Residency::RESIDENT) continue;
        auto offset = i * file->chunkBytes;
        result.push_back({*identity, offset, std::min(file->chunkBytes, file->size - offset), chunk.pins});
      }
    }
    return result;
  }
  size_t discardUnpinned() {
    size_t count = 0;
    std::lock_guard lock(state->mutex);
    for (const auto& [identity, entry] : state->files) {
      auto file = entry.file.lock();
      if (!file) continue;
      for (size_t i = 0; i < file->chunks.size(); ++i) {
        auto& chunk = file->chunks[i];
        if (chunk.status != Residency::RESIDENT || chunk.pins || chunk.pending) continue;
        // Explicit churn erases bytes and releases their pages; automatic eviction remains absent.
        if (::madvise(file->base + i * file->chunkBytes, (size_t)file->chunkBytes, MADV_DONTNEED)) {
          throw std::system_error(errno, std::generic_category(), "discard reference chunk");
        }
        chunk.status = Residency::ABSENT;
        chunk.charge.reset();
        ++count;
      }
    }
    return count;
  }
  std::shared_ptr<FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    if (!source || !account || source->identity() != identity || source->size() != size) {
      throw std::invalid_argument("cache source identity or size mismatch");
    }
    std::unique_lock lock(state->mutex);
    for (auto it = state->files.begin(); it != state->files.end();) {
      if (it->second.file.expired()) it = state->files.erase(it);
      else ++it;
    }
    auto existing = [&]() -> std::shared_ptr<File> {
      auto found = state->files.find(&identity);
      if (found != state->files.end()) {
        if (auto file = found->second.file.lock()) {
          if (file->size != size || file->resource->account != account) throw std::invalid_argument("conflicting cache open");
          return file;
        }
        // The last owner may disappear after the sweep, independently of this mutex.
        state->files.erase(found);
      }
      return {};
    };
    if (auto file = existing()) return file;
    lock.unlock();
    auto shape = source->shape();
    if (!shape.concurrency) throw std::invalid_argument("cache source concurrency must be positive");
    lock.lock();
    if (auto file = existing()) return file;
    auto resource = allocated<Resource>(state->root, state->root->budget, std::move(account));
    auto file = allocated<File>(resource, state, resource, source, shape, size, state->chunkBytes);
    state->files.emplace(&source->identity(), FileEntry{source, file});
    return file;
  }
  std::shared_ptr<Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
                                       std::shared_ptr<Ledger> parent = {}) override {
    if (!account) throw std::invalid_argument("ledger needs a pin account");
    std::lock_guard lock(state->mutex);
    if (parent) {
      auto owner = std::dynamic_pointer_cast<RefLedger>(parent);
      if (!owner) throw std::invalid_argument("foreign parent ledger");
      state->check(*owner);
      if (owner->role != role || owner->account->hook != account) throw std::invalid_argument("parent role or account mismatch");
      auto child = allocated<RefLedger>(state->root, state, owner->account, role, state->root.get(), owner);
      ++owner->borrowers;
      return child;
    }
    for (auto it = state->accounts.begin(); it != state->accounts.end();) {
      if (it->second.expired()) it = state->accounts.erase(it);
      else ++it;
    }
    std::shared_ptr<Account> group;
    auto found = state->accounts.find(account.get());
    if (found != state->accounts.end()) group = found->second.lock();
    if (!group) {
      group = allocated<Account>(state->root, account, state->root.get());
      state->accounts.emplace(account.get(), group);
    }
    return allocated<RefLedger>(state->root, state, group, role, state->root.get());
  }
  // As the production engine: the declared gap within the preferred and maximum fetch, in whole chunks.
  uint64_t chunkBytes(FileState& state) const noexcept override {
    return static_cast<File&>(state).chunkBytes;
  }

  uint64_t readThroughBytes(FileState& state) const noexcept override {
    auto& file = static_cast<File&>(state);
    uint64_t fetch = 4ULL << 20;
    for (uint64_t cap : {file.shape.preferredBytes, file.shape.maxBytes}) if (cap) fetch = std::min(fetch, cap);
    uint64_t chunks = std::min(std::max<uint64_t>(1, fetch / file.chunkBytes), file.shape.gapBytes / file.chunkBytes);
    return chunks * file.chunkBytes;
  }
  std::optional<ReadView> tryPin(Ledger& ledger, FileState& file, ReadExtent extent, PartKind) override {
    auto& owner = dynamic_cast<RefLedger&>(ledger);
    auto& input = dynamic_cast<File&>(file);
    std::lock_guard lock(state->mutex);
    state->check(owner); state->check(input, extent);
    if (!state->resident(input, extent)) return std::nullopt;
    return state->pin(owner, input.shared_from_this(), extent);
  }
  SubmitResult submit(Ledger& ledger, std::span<const CacheRead> required,
      std::span<const CacheRead> advisory, std::span<CacheResult> results, RequestControl* caller,
      const ReadContextPtr& context) noexcept override {
    assert(required.size() == results.size());
    SubmitResult submitted;
    auto interrupted = [&] {
      if (!caller) return false;
      submitted.interruption = caller->observe();
      return submitted.interruption != RequestControl::StopReason::NONE;
    };
    if (interrupted()) return submitted;
    Submission* submission = nullptr;
    auto& resource = *state->root;
    try {
      if (!required.empty()) {
        auto& owner = dynamic_cast<RefLedger&>(ledger);
        if (owner.owner != state) throw std::invalid_argument("foreign ledger");
        void* memory = resource.allocate(sizeof(Submission), alignof(Submission));
        try { submission = new (memory) Submission(owner, required); }
        catch (...) { resource.deallocate(memory, sizeof(Submission), alignof(Submission)); throw; }
        submitted.pending.reset(submission);
      }
    } catch (...) { return {{}, std::current_exception()}; }

    std::unique_lock lock(state->mutex);
    for (size_t i = 0; i < required.size(); ++i) {
      if (interrupted()) break;
      auto& demand = submission->demands[i];
      try {
        state->check(submission->ledger);
        if (!demand.file) throw std::invalid_argument("foreign cache file");
        state->check(*demand.file, demand.extent);
        demand.protect();
        state->plan(demand.file, demand.extent, &demand, caller, isMetadata(required[i].kind), context);
        if (demand.dependencies.empty()) results[i].view = state->pin(submission->ledger, demand.file, demand.extent);
      } catch (const RequestInterrupted& stop) {
        submitted.interruption = stop.reason;
      } catch (...) {
        results[i].error = std::current_exception();
      }
      if (demand.dependencies.empty()) demand.drop();
      else ++submission->pending;
    }
    for (const auto& read : advisory) {
      if (interrupted()) break;
      try {
        auto file = std::dynamic_pointer_cast<File>(read.file);
        if (!file) throw std::invalid_argument("foreign advisory file");
        state->check(*file, read.extent);
        state->plan(file, read.extent, nullptr, caller, isMetadata(read.kind), context);
      } catch (const RequestInterrupted& stop) {
        submitted.interruption = stop.reason;
        break;
      } catch (...) { /* Advisory admission and read failures have no recipient. */ }
    }
    state->changed.notify_all();
    lock.unlock();
    if (submission && !submission->pending) submitted.pending.reset();
    return submitted;
  }
  void adopt(Ledger& parent, Ledger& round) noexcept override {
    auto& target = dynamic_cast<RefLedger&>(parent);
    auto& source = dynamic_cast<RefLedger&>(round);
    std::shared_ptr<RefLedger> keepParent;
    std::lock_guard lock(state->mutex);
    assert(&target != &source && target.owner == state && source.owner == state);
    assert(!target.closed && !target.adopted && !source.closed && !source.adopted);
    assert(target.account == source.account && target.role == source.role);
    assert(!source.borrowers && (!source.parent || source.parent.get() == &target));
    state->prune(source, target);
    keepParent = std::move(source.parent);
    if (keepParent) --keepParent->borrowers;
    source.adopted = true;
    if (!source.pins.empty() || source.children) {
      source.next = std::move(target.children);
      target.children = source.shared_from_this();
    }
  }
  void release(Ledger& ledger) noexcept override {
    auto& owner = dynamic_cast<RefLedger&>(ledger);
    assert(owner.owner == state && !owner.adopted);
    state->release(owner);
  }
};

} // namespace

std::vector<ReferenceChunk> referenceResidentChunks(cache::CacheCore& core) {
  return dynamic_cast<ReferenceCore&>(core).residentChunks();
}
size_t discardReferenceUnpinned(cache::CacheCore& core) {
  return dynamic_cast<ReferenceCore&>(core).discardUnpinned();
}

ReferencePending referencePending(cache::FileState& input) {
  auto& file = dynamic_cast<File&>(input);
  std::lock_guard lock(file.owner->mutex);
  size_t references = 0;
  size_t sleepers = 0;
  for (const auto& chunk : file.chunks) {
    references += chunk.pending;
    if (chunk.fetch) sleepers += chunk.fetch->outcome->parkedCountForTests();
  }
  return {file.owner->liveSubmissions.load(std::memory_order_relaxed), references, sleepers};
}

std::shared_ptr<CacheCore> makeReferenceCacheCore(uint64_t budget, uint64_t chunkBytes,
                                                std::shared_ptr<AllocationAccount> account) {
  long page = ::sysconf(_SC_PAGESIZE);
  if (!account || !budget || page <= 0 || !chunkBytes || chunkBytes % (uint64_t)page || chunkBytes > SIZE_MAX) {
    throw std::invalid_argument("invalid reference cache budget, account or chunk size");
  }
  auto resource = std::make_shared<Resource>(std::make_shared<Budget>(budget), std::move(account));
  auto state = allocated<State>(resource, resource, chunkBytes);
  auto core = allocated<ReferenceCore>(resource, state);
  state->worker = std::thread([state]() noexcept { state->run(); });
  return core;
}

} // namespace luxir::test
