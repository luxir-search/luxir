// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include "Directory.h"

namespace luxir {

class WriterSupersededError : public std::runtime_error {
public:
  WriterSupersededError() : std::runtime_error("index writer was superseded") {}
};

// The version fences every publication by one writer lifetime. Only a catalog
// reservation creates STATE; removing it fences every existing writer.
struct IncarnationState {
  struct Value {
    uint64_t rev = 0;
    uint64_t epoch = 0;
    std::string owner;
    std::string tip;
  };
  Value value;
  Directory::PublicationVersion version;

  static std::string encode(const Value& value);
  static IncarnationState decode(Directory::Publication publication);
  static std::optional<IncarnationState> read(Directory& dir);
  static IncarnationState claim(Directory& dir);
  // One attempt against a version read before confirming catalog assignment.
  static std::optional<IncarnationState> claim(Directory& dir, const IncarnationState& before);
  // After catalog reservation; an existing STATE is left intact.
  static void create(Directory& dir);
  // Follower ownership is local; source epochs occur only in the tip's name.
  static void install(Directory& dir, std::string_view tip);
  // Advance against this version, resolving an unknown outcome by observation
  // and an identical conditional replay within the directory's retry budget.
  // Once the condition is refused, recovery only reads. A confirmed tip retained
  // by a new owner succeeds and leaves this version fenced. Returns null on
  // success or the first publishFile call's PublicationNotApplied exception
  // if it certifies that the swap cannot apply. A durability barrier failure
  // after possible installation, or during confirmation, throws and requires
  // retaining the candidate, as does any other unrecovered failure.
  [[nodiscard]] std::exception_ptr advance(Directory& dir, std::string_view tip);
};
}
