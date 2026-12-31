// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "IncarnationState.h"
#include <array>
#include <glaze/glaze.hpp>
#include "luxir/util/Uuid.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"
#include <thread>

namespace luxir {
namespace {
void durable(Directory& dir) {
  std::array<std::string, 1> names{"STATE"};
  dir.sync(names);
}

std::optional<IncarnationState> writeOnce(Directory& dir, IncarnationState::Value value,
                                         const Directory::PublishCondition& condition) {
  auto bytes = IncarnationState::encode(value);
  std::optional<Directory::PublicationVersion> version;
  try {
    version = dir.publishFile("STATE", std::as_bytes(std::span(bytes)), condition);
    if (version) Signal::emit("statePublished", &dir);
  } catch (...) {
    auto failure = std::current_exception();
    auto observed = dir.readPublished("STATE");
    if (!observed || observed->bytes != bytes) std::rethrow_exception(failure);
    durable(dir);
    version = std::move(observed->version);
  }
  if (!version) return {};
  return IncarnationState{std::move(value), std::move(*version)};
}

void increment(uint64_t& value) {
  if (value == UINT64_MAX) throw std::runtime_error("STATE counter exhausted");
  value++;
}

std::string failureMessage(const std::exception_ptr& failure) {
  try { std::rethrow_exception(failure); }
  catch (...) { return currentExceptionInfo(ErrorKind::INTERNAL).message; }
}
}

std::string IncarnationState::encode(const Value& value) { return glz::write_json(value).value(); }

IncarnationState IncarnationState::decode(Directory::Publication publication) {
  Value value;
  if (glz::read_json(value, publication.bytes) || !value.rev || value.owner.empty()) {
    throw std::runtime_error("invalid incarnation STATE");
  }
  return {std::move(value), std::move(publication.version)};
}

std::optional<IncarnationState> IncarnationState::read(Directory& dir) {
  auto publication = dir.readPublished("STATE");
  if (!publication) return {};
  return decode(std::move(*publication));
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
  increment(next.opens);
  next.owner = newUuid();
  return writeOnce(dir, std::move(next), Directory::PublishCondition::match(before.version));
}

IncarnationState::Advance IncarnationState::advance(Directory& dir, std::string_view tip,
                                                      const std::function<void()>& lostOwner, bool resumed,
                                                      bool versionsCovered) {
  outcomeUnknown = false;
  auto next = value;
  increment(next.rev);
  next.tip = tip;
  if (versionsCovered) next.opens = 0;
  const auto bytes = encode(next);
  const auto payload = std::as_bytes(std::span(bytes));
  const auto condition = Directory::PublishCondition::match(version);
  bool refused = false;
  std::exception_ptr initialFailure, lastFailure;
  std::string_view operation;
  auto recordFailure = [&](std::string_view failedOperation) {
    operation = failedOperation;
    lastFailure = std::current_exception();
    if (!initialFailure) initialFailure = lastFailure;
  };
  auto failClosed = [&] {
    if (lastFailure != initialFailure) {
      LOG_WARN("STATE swap for '{}' failed during {}: {}", next.tip, operation, failureMessage(lastFailure));
    }
    std::rethrow_exception(initialFailure);
  };

  for (int rounds = 0;; ++rounds) {
    if (!refused) {
      std::optional<Directory::PublicationVersion> applied;
      try {
        applied = dir.publishFile("STATE", payload, condition);
        refused = !applied;
      } catch (const PublicationNotApplied&) {
        if (rounds == 0 && !resumed) return {std::current_exception()};
        // An earlier attempt may still install the candidate.
        recordFailure("publish STATE");
      } catch (const PublicationNotDurable& e) {
        if (initialFailure) LOG_WARN("STATE swap for '{}' failed during publish STATE: {}", next.tip, e.what());
        throw;
      } catch (...) {
        recordFailure("publish STATE");
      }
      if (applied) {
        try {
          Signal::emit("statePublished", &dir);
          *this = IncarnationState{std::move(next), std::move(*applied)};
          return {};
        } catch (...) {
          recordFailure("notify STATE publication");
        }
      }
    }

    std::optional<Directory::Publication> publication;
    bool readFailed = false;
    try { publication = dir.readPublished("STATE"); }
    catch (...) { recordFailure("read STATE"); readFailed = true; }
    if (!readFailed) {
      if (!publication) {
        if (lostOwner) lostOwner();
        throw WriterSupersededError();
      }
      IncarnationState observed;
      try { observed = decode(std::move(*publication)); }
      catch (...) { recordFailure("decode STATE"); failClosed(); }

      bool sameOwner = observed.value.epoch == next.epoch && observed.value.owner == next.owner;
      if (!sameOwner && lostOwner) lostOwner();
      if (observed.value.tip == next.tip) {
        try { durable(dir); }
        catch (...) { recordFailure("sync STATE"); failClosed(); }
        // A takeover can retain our tip. Keep our old fence in that case.
        if (sameOwner) *this = std::move(observed);
        return {.notApplied = {}, .ownsState = sameOwner};
      }
      if (!sameOwner) throw WriterSupersededError();
      if (refused || observed.version != *condition.version) {
        throw std::runtime_error("STATE publication conflict within one writer epoch");
      }
    }

    auto delay = dir.publicationRetryDelay(rounds);
    if (!delay) {
      // Only an unknown outcome reaches here: every settling observation
      // returned or threw above.
      outcomeUnknown = true;
      failClosed();
    }
    LOG_WARN("STATE swap for '{}' entering recovery round {} after {} failed: {}",
        next.tip, rounds + 1, operation, failureMessage(lastFailure));
    if (delay->count() > 0) std::this_thread::sleep_for(*delay);
  }
}

void IncarnationState::create(Directory& dir) {
  // A fresh owner makes a recreated STATE byte-distinct, so a stale Match
  // cannot succeed against it even if filesystem metadata is reused.
  Value initial{1, 0, newUuid(), {}};
  if (writeOnce(dir, std::move(initial), Directory::PublishMode::CREATE_ONLY)) return;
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
    if (writeOnce(dir, std::move(next), Directory::PublishCondition::match(before->version))) return;
  }
}
}
