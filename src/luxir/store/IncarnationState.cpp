// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "IncarnationState.h"
#include <array>
#include <glaze/glaze.hpp>
#include "luxir/util/Uuid.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"
#include <chrono>
#include <thread>

namespace luxir {
namespace {
// A swap whose outcome is unknown is retried with backoff (50 ms doubling,
// about 0.75 s in all) before the writer fails.
constexpr int stateAttempts = 5;
constexpr std::chrono::milliseconds stateRetryDelay{50};

void durable(Directory& dir) {
  std::array<std::string, 1> names{"STATE"};
  dir.sync(names);
}
std::optional<IncarnationState> write(Directory& dir, const IncarnationState::Value& value,
                                     Directory::PublishCondition condition) {
  auto bytes = glz::write_json(value).value();
  try {
    if (auto version = dir.publishFile("STATE", std::as_bytes(std::span(bytes)), condition)) {
      Signal::emit("statePublished", &dir);
      return IncarnationState{value, *version};
    }
  } catch (...) {
    auto failure = std::current_exception();
    auto observed = dir.readPublished("STATE");
    if (observed && observed->bytes == bytes) {
      durable(dir);
      return IncarnationState{value, observed->version};
    }
    std::rethrow_exception(failure);
  }
  return {};
}
void increment(uint64_t& value) {
  if (value == UINT64_MAX) throw std::runtime_error("STATE counter exhausted");
  value++;
}
}

std::optional<IncarnationState> IncarnationState::read(Directory& dir) {
  auto publication = dir.readPublished("STATE");
  if (!publication) return {};
  Value value;
  if (glz::read_json(value, publication->bytes) || !value.rev || value.owner.empty()) {
    throw std::runtime_error("invalid incarnation STATE");
  }
  return IncarnationState{std::move(value), std::move(publication->version)};
}

IncarnationState IncarnationState::claim(Directory& dir) {
  for (;;) {
    auto before = read(dir);
    if (!before) throw WriterSupersededError();
    if (auto applied = claim(dir, *before)) return *applied;
  }
}

std::optional<IncarnationState> IncarnationState::claim(Directory& dir, const IncarnationState& before) {
  auto next = before.value;
  increment(next.rev);
  increment(next.epoch);
  next.owner = newUuid();
  return write(dir, next, Directory::PublishCondition::match(before.version));
}

void IncarnationState::advance(Directory& dir, std::string_view tip) {
  auto next = value;
  increment(next.rev);
  next.tip = tip;
  auto delay = stateRetryDelay;
  for (int attempt = 1;; attempt++) {
    std::exception_ptr failure;
    std::optional<IncarnationState> observed;
    try {
      if (auto applied = write(dir, next, Directory::PublishCondition::match(version))) { *this = std::move(*applied); return; }
    } catch (...) { failure = std::current_exception(); }
    bool resolved = true;
    try { observed = read(dir); }
    catch (...) { resolved = false; if (!failure) failure = std::current_exception(); }
    if (resolved) {
      if (observed && observed->value.tip == tip) {
        durable(dir);
        // A takeover may retain our tip. It proves the commit, but the next
        // publication must still use our old ownership and conflict.
        if (observed->value.epoch == value.epoch && observed->value.owner == value.owner) *this = *observed;
        return;
      }
      if (!observed || observed->value.epoch != value.epoch || observed->value.owner != value.owner) {
        throw WriterSupersededError();
      }
      if (!failure) throw std::runtime_error("STATE publication conflict within one writer epoch");
    }
    // The outcome is unknown, or STATE still names the previous tip while the
    // failed swap may land later. Never treat it as refused: re-issue the
    // identical conditional write, so at most one attempt applies and a lost
    // condition then resolves by a read.
    if (attempt >= stateAttempts) std::rethrow_exception(failure);
    LOG_WARN("STATE swap outcome unresolved (attempt {} of {}); retrying", attempt, stateAttempts);
    std::this_thread::sleep_for(delay);
    delay *= 2;
  }
}

void IncarnationState::create(Directory& dir) {
  // A fresh owner makes a recreated STATE byte-distinct, so a stale Match
  // cannot succeed against it even if filesystem metadata is reused.
  Value initial{1, 0, newUuid(), {}};
  if (write(dir, initial, Directory::PublishMode::CREATE_ONLY)) return;
  if (!read(dir)) throw WriterSupersededError();
  durable(dir);
}

void IncarnationState::install(Directory& dir, std::string_view tip) {
  for (;;) {
    auto before = read(dir);
    if (!before) throw WriterSupersededError();
    auto next = before->value;
    if (next.tip == tip) { durable(dir); return; }
    increment(next.rev);
    next.tip = tip;
    if (write(dir, next, Directory::PublishCondition::match(before->version))) return;
  }
}
}
