// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ObjectUpload.h"
#include "Crc64Nvme.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace luxir {
namespace {

enum class UploadIntent { CREATE, UPLOAD_OR_REUSE };

void checkStop(std::stop_token stop) {
  if (stop.stop_requested()) throw ObjectStoreError(ObjectStoreError::Kind::CANCELLED, "object upload cancelled");
}

void readBytes(ReadSource& source, uint64_t offset, std::span<std::byte> dest, std::stop_token stop) {
  auto limit = source.shape().maxBytes;
  while (!dest.empty()) {
    checkStop(stop);
    auto count = limit ? std::min<uint64_t>(limit, dest.size()) : dest.size();
    ReadOp op{offset, count, (char*)dest.data()};
    auto done = std::make_shared<std::promise<std::exception_ptr>>();
    auto result = done->get_future();
    source.read(std::span(&op, 1), [done](size_t, std::exception_ptr error) { done->set_value(std::move(error)); });
    if (auto error = result.get()) std::rethrow_exception(error);
    offset += count;
    dest = dest.subspan(count);
  }
}

void verifyTaken(ObjectStore& store, std::string_view key, const ObjectStore::Mutation& result,
                 ObjectStore::Checksum expected, UploadIntent intent, std::stop_token stop,
                 std::span<const std::byte> small = {}) {
  if (intent == UploadIntent::CREATE && result.outcome == ObjectStore::Outcome::REFUSED) {
    throw ObjectStoreError(ObjectStoreError::Kind::VERSION_CHANGED, "object already exists: " + std::string(key));
  }
  // An upload that only ran out of retries can be repeated on a new file, unless its proof read failed for good.
  const auto& last = result.lastFailure;
  bool exhausted = last && last->kind == ObjectStoreError::Kind::RETRY_EXHAUSTED;
  // A multipart Complete went unanswered and its replay was told that the upload is gone: it was completed
  // by the first attempt, or aborted, or is still on its way. This key stays unknown, and the same bytes
  // can go to a new file once the proof read shows no object here or cannot be answered.
  bool lost = intent == UploadIntent::CREATE && expected.size > objectSinglePutBytes &&
      result.outcome == ObjectStore::Outcome::UNKNOWN && result.firstAmbiguous &&
      last && last->kind == ObjectStoreError::Kind::CONFIGURATION &&
      (last->status == 404 || last->status == 200) && last->code == "NoSuchUpload";
  auto unresolved = [&](bool retry, std::string_view proof = {}) {
    return PublicationOutcomeUnknown("cannot confirm object upload: " + std::string(key) + result.diagnostic() +
                                         (lost && retry ? " proof=" + std::string(proof) : ""),
                                     retry ? FileIOException::Retry::FRESH_OUTPUT : FileIOException::Retry::NEVER);
  };
  auto observe = [&](auto&& read) {
    try { return read(); }
    catch (const ObjectStoreError& e) {
      if (result.outcome == ObjectStore::Outcome::UNKNOWN) {
        throw unresolved((exhausted || lost) && e.kind() == ObjectStoreError::Kind::RETRY_EXHAUSTED, "retry_exhausted");
      }
      throw;
    } catch (...) {
      if (result.outcome == ObjectStore::Outcome::UNKNOWN) throw unresolved(false);
      throw;
    }
  };
  auto proof = observe([&] { return store.checksum(key, stop); });
  if (proof) {
    if (proof->size == expected.size && proof->crc64nvme == expected.crc64nvme) return;
    throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + std::string(key));
  }
  if (expected.size <= objectSinglePutBytes) {
    if (auto found = observe([&] { return store.probe(key, stop); })) {
      if (found->size != expected.size) {
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already has a different size: " + std::string(key));
      }
      if (auto actual = observe([&] { return store.getWhole(key, expected.size, stop); })) {
        if (actual->bytes.size() == small.size() &&
            (small.empty() || std::memcmp(actual->bytes.data(), small.data(), small.size()) == 0)) return;
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + std::string(key));
      }
    }
  }
  if (result.outcome == ObjectStore::Outcome::UNKNOWN) {
    throw unresolved(exhausted || (lost && proof.error() == ObjectStore::ChecksumMiss::ABSENT), "absent");
  }
  throw ObjectStoreError(ObjectStoreError::Kind::CONFIGURATION,
                         "cannot verify taken object without a full checksum or small body: " + std::string(key));
}

} // namespace

void proveObjectConditions(ObjectStore& store, std::string_view key, std::stop_token stop) {
  using Outcome = ObjectStore::Outcome;
  auto bytes = [](std::string_view value) { return std::as_bytes(std::span(value)); };
  auto cleanup = scope_guard([&] {
    try { store.remove(key, stop); } catch (...) {}
  });
  auto expect = [&](const ObjectStore::Mutation& result, Outcome wanted) {
    if (result.outcome == Outcome::UNKNOWN) {
      // A complete 501 reply says the store lacks the operation, which asking again would not change.
      if (result.lastFailure && result.lastFailure->status == 501 &&
          result.lastFailure->kind == ObjectStoreError::Kind::CONFIGURATION) {
        throw ObjectConditionsUnsupported("bucket does not implement conditional publication" + result.diagnostic());
      }
      throw ObjectStoreError(ObjectStoreError::Kind::RETRY_EXHAUSTED,
                             "bucket capability probe has an unknown outcome" + result.diagnostic());
    }
    if (result.outcome != wanted) throw ObjectConditionsUnsupported("bucket does not honor conditional publication");
  };
  auto create = ObjectStore::Condition::createOnly();
  auto first = store.put(key, bytes("one"), create, stop);
  expect(first, Outcome::APPLIED);
  expect(store.put(key, bytes("two"), create, stop), Outcome::REFUSED);
  auto second = store.put(key, bytes("two"), ObjectStore::Condition::match(first.version), stop);
  expect(second, Outcome::APPLIED);
  expect(store.put(key, bytes("three"), ObjectStore::Condition::match(first.version), stop), Outcome::REFUSED);
  auto upload = store.beginUpload(key, stop);
  auto abort = scope_guard([&] { try { store.abortUpload(upload); } catch (...) {} });
  auto part = store.putPart(upload, 1, bytes("three"), stop);
  expect(store.completeUpload(upload, std::span(&part, 1), {5, part.checksum}, stop), Outcome::REFUSED);
  auto observed = store.getWhole(key, 32, stop);
  if (!observed || observed->bytes != "two" || observed->version != second.version) {
    throw ObjectConditionsUnsupported("bucket capability probe changed the protected object");
  }
}

struct UploadWorkers::State {
  struct Queue {
    uint64_t limit;
    uint64_t bytes = 0; // Charged during known-size fills, queued jobs and transfers including retries.
    size_t drainWaiters = 0; // Let existing jobs drain before an exact fit or a wide loan.
    std::deque<std::move_only_function<void()>> jobs = {};
  };
  struct Flight {
    State* state;
    Queue* queue;
    uint64_t bytes;

    Flight(State& state, Queue& queue, uint64_t bytes) : state(&state), queue(&queue), bytes(bytes) {}
    Flight(Flight&& other) noexcept : state(std::exchange(other.state, nullptr)), queue(other.queue), bytes(other.bytes) {}
    ~Flight() { release(); }
    void release(bool toTail = false) noexcept {
      if (!state) return;
      const std::lock_guard lock(state->mutex);
      if (toTail) state->retainTail(bytes);
      queue->bytes -= bytes;
      state->changed.notify_all();
      state = nullptr;
    }
  };

  ObjectStore& store;
  std::mutex mutex;
  std::condition_variable_any changed;
  Queue bulk;
  Queue foreground;
  std::atomic<uint64_t> tails = 0;
  std::atomic<uint64_t> peakTails = 0;
  std::atomic<uint64_t> allocated = 0;
  uint64_t peakFlight = 0;
  size_t waitingForFlight = 0;
  std::vector<std::jthread> threads; // Joined before the queues and mutex go away.

  State(ObjectStore& store, Limits limits)
      : store(store), bulk{limits.bulkBytes}, foreground{limits.foregroundBytes} {
    if (!limits.bulkBytes || !limits.foregroundBytes || !limits.bulkWorkers) {
      throw std::invalid_argument("object upload workers need a nonzero flight window and workers");
    }
    for (uint32_t i = 0; i < limits.bulkWorkers; ++i) {
      threads.emplace_back([this](std::stop_token stop) { run(bulk, stop); });
    }
    threads.emplace_back([this](std::stop_token stop) { run(foreground, stop); });
  }

  Queue& queueFor(UploadLane lane) { return lane == UploadLane::BULK ? bulk : foreground; }

  Flight acquire(UploadLane lane, uint64_t bytes, std::stop_token stop, bool fromTail = false) {
    auto& queue = queueFor(lane);
    if (bytes > queue.limit && bytes <= objectSinglePutBytes) throw std::invalid_argument("upload flight window is too small");
    bool needsEmpty = bytes >= queue.limit;
    std::unique_lock lock(mutex);
    if (needsEmpty) ++queue.drainWaiters;
    auto forget = scope_guard([&] {
      if (!needsEmpty) return;
      --queue.drainWaiters;
      changed.notify_all();
    });
    auto ready = [&] {
      if (needsEmpty) return queue.bytes == 0;
      return !queue.drainWaiters && queue.bytes <= queue.limit && bytes <= queue.limit - queue.bytes;
    };
    if (!ready()) {
      ++waitingForFlight;
      auto leave = scope_guard([&] { --waitingForFlight; });
      changed.wait(lock, stop, ready);
    }
    checkStop(stop);
    if (fromTail) releaseTail(bytes);
    queue.bytes += bytes;
    peakFlight = std::max(peakFlight, bulk.bytes + foreground.bytes);
    return Flight(*this, queue, bytes);
  }

  void enqueue(UploadLane lane, std::move_only_function<void()> job) {
    const std::lock_guard lock(mutex);
    queueFor(lane).jobs.push_back(std::move(job));
    changed.notify_all();
  }

  void retainTail(uint64_t bytes) {
    auto now = tails.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    auto peak = peakTails.load(std::memory_order_relaxed);
    while (now > peak && !peakTails.compare_exchange_weak(peak, now, std::memory_order_relaxed)) {}
  }

  void releaseTail(uint64_t bytes) {
    tails.fetch_sub(bytes, std::memory_order_relaxed);
  }

  void run(Queue& queue, std::stop_token stop) {
    std::unique_lock lock(mutex);
    while (changed.wait(lock, stop, [&] { return !queue.jobs.empty(); })) {
      auto job = std::move(queue.jobs.front());
      queue.jobs.pop_front();
      lock.unlock();
      job();
      lock.lock();
    }
  }
};

UploadWorkers::UploadWorkers(ObjectStore& store) : UploadWorkers(store, Limits()) {}
UploadWorkers::UploadWorkers(ObjectStore& store, Limits limits) : state(std::make_unique<State>(store, limits)) {}
UploadWorkers::~UploadWorkers() = default;

UploadWorkers::Stats UploadWorkers::stats() const {
  const std::lock_guard lock(state->mutex);
  return {state->tails.load(std::memory_order_relaxed), state->peakTails.load(std::memory_order_relaxed),
          state->bulk.bytes + state->foreground.bytes, state->peakFlight,
          state->allocated.load(std::memory_order_relaxed), state->waitingForFlight};
}

uint64_t objectUploadPartBytes(uint64_t size) {
  if (size > ObjectStore::maxObjectBytes) throw std::invalid_argument("object exceeds multipart size limit");
  return size <= objectSinglePutBytes ? size :
      std::max(objectSinglePutBytes, (size + ObjectStore::maxParts - 1) / ObjectStore::maxParts);
}

uint64_t objectStreamingPartBytes(uint32_t number) {
  if (!number || number > ObjectStore::maxParts) throw std::invalid_argument("invalid streaming part number");
  constexpr uint64_t widths[] = {8ULL << 20, 32ULL << 20, 128ULL << 20, 512ULL << 20, 768ULL << 20};
  return widths[std::min((number - 1) / 1000, 4u)];
}

struct ObjectUpload::State {
  enum class Phase { OPEN, SEALED, FINISHED };

  struct Buffer {
    UploadWorkers::State& workers;
    std::optional<UploadWorkers::State::Flight> flight;
    std::unique_ptr<std::byte[]> bytes;
    size_t capacity;

    Buffer(UploadWorkers::State& workers, size_t capacity,
           std::optional<UploadWorkers::State::Flight> flight = {})
        : workers(workers), flight(std::move(flight)), bytes(std::make_unique_for_overwrite<std::byte[]>(capacity)),
          capacity(capacity) {
      workers.allocated.fetch_add(capacity, std::memory_order_relaxed);
      if (!this->flight) workers.retainTail(capacity);
    }
    Buffer(Buffer&&) noexcept = default;
    ~Buffer() {
      if (!bytes) return;
      bytes.reset(); // Free the allocation before returning its credit.
      workers.allocated.fetch_sub(capacity, std::memory_order_relaxed);
      if (!flight) workers.releaseTail(capacity);
    }
    void charge(UploadLane lane, std::stop_token stop) {
      if (!flight) flight.emplace(workers.acquire(lane, capacity, stop, true));
    }
    void returnToProducer() {
      flight->release(true);
      flight.reset();
    }
  };

  UploadWorkers::State& workers;
  ObjectStore& store;
  std::string key;
  std::optional<uint64_t> knownSize;
  UploadIntent intent;
  UploadCheck check;
  std::stop_source stop;
  std::stop_callback<std::function<void()>> external;
  std::optional<ObjectStore::Checksum> existing; // Reuse can verify the source without uploading it.
  std::optional<ObjectStore::Upload> session; // Set before the first part is queued, cleared after draining.
  std::optional<std::chrono::steady_clock::time_point> beganAt; // Includes a Begin whose reply was lost.

  std::optional<Buffer> tail;
  size_t used = 0;
  size_t offered = 0;
  uint64_t size = 0;
  uint32_t nextPart = 1;
  uint32_t widthOffset = 0; // Tests advance the width schedule without sending earlier tiers.
  std::byte overflow; // The first byte after 8 MiB triggers multipart only when accepted.
  Phase phase = Phase::OPEN;
  alignas(64) XXH3_state_t hash;
  Crc64Nvme crc;

  mutable std::mutex mutex;
  std::condition_variable drained;
  size_t pending = 0;
  std::exception_ptr failure;
  std::map<uint32_t, ObjectStore::Part> tags;
  std::optional<Buffer> returnedTail; // Direct wide parts loan their tail until transfer finishes.

  State(UploadWorkers& workers, std::string_view key, std::optional<uint64_t> knownSize,
        UploadCheck check, std::stop_token externalStop)
      : workers(*workers.state), store(this->workers.store), key(key), knownSize(knownSize),
        intent(knownSize ? UploadIntent::UPLOAD_OR_REUSE : UploadIntent::CREATE), check(std::move(check)),
        external(externalStop, [this] { stop.request_stop(); }) {
    if (key.empty()) throw std::invalid_argument("object upload needs a key");
    checkStop(stop.get_token());
    XXH3_64bits_reset(&hash);
    if (!knownSize) Signal::emit("objectStreamingWidthOffset", &widthOffset);
    if (knownSize && *knownSize > objectSinglePutBytes) {
      objectUploadPartBytes(*knownSize);
      if (auto found = store.checksum(key, stop.get_token())) existing = *found;
      if (existing && existing->size != *knownSize) {
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED,
                               "object already has a different size: " + this->key);
      }
    }
  }

  ~State() { cleanup(); }

  std::exception_ptr firstFailure() const noexcept {
    const std::lock_guard lock(mutex);
    return failure;
  }

  void checkFailure() const {
    const std::lock_guard lock(mutex);
    if (failure) std::rethrow_exception(failure);
    checkStop(stop.get_token());
  }

  void fail(std::exception_ptr error) {
    bool first;
    {
      const std::lock_guard lock(mutex);
      first = !failure;
      if (first) failure = std::move(error);
    }
    stop.request_stop();
    if (first && check.failed) {
      try { check.failed(); } catch (...) {}
    }
  }

  void drain() {
    std::unique_lock lock(mutex);
    drained.wait(lock, [&] { return pending == 0; });
  }

  void cleanup() noexcept {
    stop.request_stop();
    drain();
    if (session) {
      try { store.abortUpload(*session); } catch (...) {}
      session.reset();
    }
    tail.reset();
    returnedTail.reset();
  }

  size_t width() const {
    if (existing) return (size_t)std::min<uint64_t>(1 << 20, workers.queueFor(check.lane).limit);
    return (size_t)(knownSize ? objectUploadPartBytes(*knownSize) : objectStreamingPartBytes(nextPart + widthOffset));
  }

  size_t tailCapacity() const noexcept { return tail ? tail->capacity : 0; }

  uint64_t remaining() const { return knownSize.value_or(ObjectStore::maxObjectBytes) - size; }

  ObjectStore::Condition::Admission admission() const {
    using Condition = ObjectStore::Condition;
    return check.lane == UploadLane::FOREGROUND ? Condition::SMALL_UPLOAD : Condition::BULK;
  }

  ObjectStore::Mutation putSingle(std::span<const std::byte> bytes, uint64_t expectedCrc) {
    auto condition = ObjectStore::Condition::createOnly();
    condition.admission = admission();
    condition.crc64nvme = expectedCrc;
    return store.put(key, bytes, condition, stop.get_token());
  }

  void grow(size_t need) {
    auto capacity = tailCapacity();
    if (need <= capacity) return;
    if (knownSize) {
      auto next = (size_t)std::min<uint64_t>(width(), remaining());
      tail.emplace(workers, next, workers.acquire(check.lane, next, stop.get_token()));
      return;
    }
    auto next = std::min(width(), std::max({need, capacity * 2, size_t(64 << 10)}));
    Buffer buffer(workers, next);
    if (used) std::memcpy(buffer.bytes.get(), tail->bytes.get(), used);
    tail.emplace(std::move(buffer));
  }

  bool stagedFirstPart() const { return !knownSize && !session && used == objectSinglePutBytes; }

  std::span<std::byte> writable(size_t hint) {
    checkFailure();
    if (phase != Phase::OPEN) throw std::logic_error("object upload is sealed");
    if (!remaining()) {
      offered = 0;
      return {};
    }
    if (stagedFirstPart()) {
      offered = 1;
      return std::span(&overflow, 1);
    }
    grow(used + std::min<uint64_t>(remaining(), std::max(hint, size_t(1))));
    offered = std::min<uint64_t>(tail->capacity - used, remaining());
    return {tail->bytes.get() + used, offered};
  }

  void accept(size_t count) {
    checkFailure();
    if (phase != Phase::OPEN) throw std::logic_error("object upload is sealed");
    if (count > remaining()) throw std::length_error("object exceeds upload size limit");
    if (count > std::exchange(offered, 0)) throw std::invalid_argument("object upload count exceeds writable span");
    if (!count) return;
    if (stagedFirstPart()) {
      submit();
      grow(1);
      tail->bytes[0] = overflow;
    }
    auto bytes = std::span(tail->bytes.get() + used, count);
    XXH3_64bits_update(&hash, bytes.data(), bytes.size());
    crc.update(bytes);
    used += count;
    size += count;
    if (used == width()) {
      if (existing) used = 0; // The preflight proof only needs the ordered checksums.
      else if (session || (knownSize && *knownSize > objectSinglePutBytes)) submit();
    }
  }

  void submit() {
    if (!session) {
      beganAt = std::chrono::steady_clock::now();
      session = store.beginUpload(key, stop.get_token(), admission());
    }
    // Direct wide parts loan their tail. Known-size fills drop the allocation with its credit.
    bool loan = !knownSize && tail->capacity > objectSinglePutBytes;
    tail->charge(check.lane, stop.get_token());
    auto length = std::exchange(used, 0);
    auto number = nextPart++;
    auto job = [this, buffer = std::exchange(tail, std::nullopt), length, number, loan]() mutable {
      bool returned = false;
      try {
        checkStop(stop.get_token());
        auto part = store.putPart(*session, number, std::span(buffer->bytes.get(), length), stop.get_token());
        {
          const std::lock_guard lock(mutex);
          tags.emplace(number, std::move(part));
        }
        if (check.confirmed) check.confirmed(length);
        returned = loan;
      } catch (...) {
        fail(std::current_exception());
      }
      if (returned) buffer->returnToProducer();
      else buffer.reset();
      {
        const std::lock_guard lock(mutex);
        if (returned) {
          returnedTail.emplace(std::move(*buffer));
          buffer.reset();
        }
        --pending;
        drained.notify_all();
      }
    };
    {
      const std::lock_guard lock(mutex);
      ++pending;
    }
    try {
      workers.enqueue(check.lane, std::move(job));
    } catch (...) {
      const std::lock_guard lock(mutex);
      --pending;
      throw;
    }
    if (loan) {
      drain();
      if (returnedTail) {
        tail.emplace(std::move(*returnedTail));
        returnedTail.reset();
      }
      checkFailure();
    }
  }

  uint64_t seal() {
    checkFailure();
    if (phase != Phase::OPEN) throw std::logic_error("object upload is sealed");
    if (knownSize && size != *knownSize) throw std::length_error("object upload size differs from source");
    auto digest = XXH3_64bits_digest(&hash);
    if (check.xxh3 && *check.xxh3 != digest) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "local file checksum differs from manifest: " + key);
    }
    phase = Phase::SEALED;
    return digest;
  }

  void finish() {
    if (phase == Phase::FINISHED) throw std::logic_error("object upload already finished");
    auto done = scope_guard([&] { cleanup(); });
    auto sealed = std::exchange(phase, Phase::FINISHED) == Phase::SEALED;
    checkFailure();
    if (!sealed) throw std::logic_error("object upload must be sealed before finish");
    ObjectStore::Checksum expected{size, crc.value()};
    if (existing) {
      if (expected.crc64nvme != existing->crc64nvme) {
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + key);
      }
      if (check.confirmed) check.confirmed(size);
      return;
    }
    if (!session) {
      std::span<const std::byte> bytes;
      if (tail) {
        tail->charge(check.lane, stop.get_token());
        bytes = {tail->bytes.get(), (size_t)size};
      }
      auto result = putSingle(bytes, expected.crc64nvme);
      if (result.outcome != ObjectStore::Outcome::APPLIED) {
        verifyTaken(store, key, result, expected, intent, stop.get_token(), bytes);
      }
      if (check.confirmed) check.confirmed(size);
      return;
    }
    if (used) submit();
    drain();
    checkFailure();
    tail.reset();
    std::vector<ObjectStore::Part> ordered;
    ordered.reserve(tags.size());
    for (auto& [number, tag] : tags) ordered.push_back(std::move(tag));
    auto result = store.completeUpload(*session, ordered, expected, stop.get_token());
    // A matching object checksum does not identify the upload session that installed it.
    if (result.outcome == ObjectStore::Outcome::APPLIED) session.reset();
    else verifyTaken(store, key, result, expected, intent, stop.get_token());
  }
};

ObjectUpload::ObjectUpload(UploadWorkers& workers, std::string_view key, std::optional<uint64_t> size,
                           UploadCheck check, std::stop_token stop)
    : state(std::make_unique<State>(workers, key, size, std::move(check), stop)) {}
ObjectUpload::~ObjectUpload() = default;
ObjectUpload::ObjectUpload(ObjectUpload&&) noexcept = default;

std::span<std::byte> ObjectUpload::writable(size_t hint) {
  try { return state->writable(hint); }
  catch (...) { state->fail(std::current_exception()); state->checkFailure(); throw; }
}

void ObjectUpload::accept(size_t count) {
  try { state->accept(count); }
  catch (...) { state->fail(std::current_exception()); state->checkFailure(); }
}

uint64_t ObjectUpload::seal() {
  try { return state->seal(); }
  catch (...) { state->fail(std::current_exception()); state->checkFailure(); throw; }
}

void ObjectUpload::finish() {
  try { state->finish(); }
  catch (...) { state->fail(std::current_exception()); state->checkFailure(); }
}
size_t ObjectUpload::tailCapacity() const noexcept { return state->tailCapacity(); }
uint64_t ObjectUpload::size() const noexcept { return state->size; }
std::optional<std::chrono::steady_clock::time_point> ObjectUpload::firstBegin() const noexcept {
  return state->beganAt;
}
void ObjectUpload::checkFailure() const { state->checkFailure(); }
std::exception_ptr ObjectUpload::firstFailure() const noexcept { return state->firstFailure(); }
void ObjectUpload::cancel() noexcept { state->stop.request_stop(); }

ObjectUpload createObject(UploadWorkers& workers, std::string_view key, UploadLane lane, std::stop_token stop,
                          std::function<void()> failed) {
  return ObjectUpload(workers, key, {}, {.lane = lane, .failed = std::move(failed)}, stop);
}

void uploadOrReuseObject(UploadWorkers& workers, std::string_view key, ReadSource& source,
                         std::stop_token stop, const UploadCheck& check) {
  auto size = source.size();
  ObjectUpload upload(workers, key, size, check, stop);
  for (uint64_t offset = 0; offset < size;) {
    auto dest = upload.writable();
    try {
      readBytes(source, offset, dest, upload.state->stop.get_token());
    } catch (...) {
      upload.state->fail(std::current_exception());
      upload.checkFailure();
    }
    upload.accept(dest.size());
    offset += dest.size();
  }
  upload.seal();
  upload.finish();
}

} // namespace luxir
