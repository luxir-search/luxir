// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <ranges>
#include <set>
#include <thread>
#include <vector>
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/ReadSource.h"
#include "ReferenceStorage.h"

namespace luxir::test {

// Holds source completions until every expected op is issued, then releases them in reverse order.
class SourceGate {
  struct Completion {
    ReadDone done;
    size_t slot;
    std::exception_ptr error;
  };
  struct State {
    mutable std::mutex mutex;
    std::condition_variable_any reached;
    size_t expected;
    size_t submitted = 0;
    size_t delivered = 0;
    bool open = false;
    bool expired = false;
    std::vector<Completion> held;
    explicit State(size_t expected) : expected(expected) { held.reserve(expected); }
    void deliver(const ReadDone& done, size_t slot, std::exception_ptr error) noexcept {
      {
        std::lock_guard lock(mutex);
        ++delivered;
      }
      done(slot, std::move(error));
    }
  };
  std::shared_ptr<State> state;
  std::jthread releaser;  // The worker owns its state even if a completion drops the gate's last owner.
public:
  SourceGate(size_t expected, std::chrono::milliseconds patience) : state(std::make_shared<State>(expected)) {
    releaser = std::jthread([state = state, patience](std::stop_token stop) {
      std::vector<Completion> release;
      {
        std::unique_lock lock(state->mutex);
        bool full = state->reached.wait_for(lock, stop, patience, [&] { return state->submitted >= state->expected; });
        state->expired = !full && !stop.stop_requested();
        state->open = true;
        release = std::move(state->held);
      }
      for (auto& completion : std::views::reverse(release)) {
        state->deliver(completion.done, completion.slot, std::move(completion.error));
      }
    });
  }
  ~SourceGate() {
    if (releaser.get_id() == std::this_thread::get_id()) releaser.detach();
  }
  void submit(size_t count) noexcept {
    std::lock_guard lock(state->mutex);
    state->submitted += count;
    if (state->submitted >= state->expected) state->reached.notify_all();
  }
  void complete(const ReadDone& done, size_t slot, std::exception_ptr error) noexcept {
    try {
      std::lock_guard lock(state->mutex);
      if (!state->open) { state->held.push_back({done, slot, error}); return; }
    } catch (...) { error = std::current_exception(); }
    state->deliver(done, slot, std::move(error));
  }
  bool timedOut() const { std::lock_guard lock(state->mutex); return state->expired; }
  size_t submissions() const { std::lock_guard lock(state->mutex); return state->submitted; }
  size_t deliveries() const { std::lock_guard lock(state->mutex); return state->delivered; }
};

class AutoGatedReadSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  std::shared_ptr<SourceGate> gate;
  bool fail;
public:
  AutoGatedReadSource(std::shared_ptr<ReadSource> inner, std::shared_ptr<SourceGate> gate, bool fail)
      : inner(std::move(inner)), gate(std::move(gate)), fail(fail) {}
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    try {
      ReadDone completion = [gate = gate, done](size_t slot, std::exception_ptr error) noexcept {
        gate->complete(done, slot, std::move(error));
      };
      if (fail) {
        auto error = std::make_exception_ptr(FileIOException("injected source failure"));
        for (size_t i = 0; i < ops.size(); ++i) completion(i, error);
      } else inner->read(ops, std::move(completion));
    } catch (...) {
      auto error = std::current_exception();
      for (size_t i = 0; i < ops.size(); ++i) done(i, error);
    }
    gate->submit(ops.size());
  }
};

// Source gates sit below the image; logical strict checks belong above this directory.
class GatedDirectory : public DelegatingDirectory {
  std::shared_ptr<ReferenceStorage> storage = std::make_shared<ReferenceStorage>();
  class Checksum final : public ChecksumReader {
    std::shared_ptr<ChecksumReader> inner;
    std::shared_ptr<ReferenceStorage> storage;
    std::shared_ptr<ReadSource> heldSource;  // Same verified handle, including after replacement or unlink.
  public:
    Checksum(std::shared_ptr<ChecksumReader> inner, std::shared_ptr<ReferenceStorage> storage,
             std::shared_ptr<SourceGate> gate, bool fail)
        : inner(std::move(inner)), storage(std::move(storage)),
          heldSource(std::make_shared<AutoGatedReadSource>(this->inner->source(), std::move(gate), fail)) {}
    uint64_t size() const override { return inner->size(); }
    std::shared_ptr<ReadSource> source() override { return heldSource; }
    FileCheck checksum(const std::function<void(size_t)>& progress) override { return inner->checksum(progress); }
    std::shared_ptr<InputFile> map() override { return storage->open(heldSource); }
  };
public:
  std::shared_ptr<SourceGate> gate;
  std::set<std::string, std::less<>> failing;
  GatedDirectory(std::shared_ptr<Directory> inner, size_t expected, std::chrono::milliseconds patience)
      : DelegatingDirectory(std::move(inner)), gate(std::make_shared<SourceGate>(expected, patience)) {}
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    return std::make_shared<AutoGatedReadSource>(std::move(source), gate, failing.contains(name));
  }
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto source = openSource(name, options);
    return source ? storage->open(std::move(source)) : nullptr;
  }
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override {
    auto reader = delegate->openChecksum(name, direct);
    if (!reader) return {};
    return std::make_shared<Checksum>(std::move(reader), storage, gate, failing.contains(name));
  }
};

} // namespace luxir::test
