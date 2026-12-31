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
    // Writer opens since the tip's versions covered every version handed out
    // before them (advance's versionsCovered). An open starts its versions
    // that many gaps past the manifest's, so opens from one manifest, each
    // lost before it committed, do not hand out the same ones.
    uint64_t opens = 0;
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
  struct Advance {
    std::exception_ptr notApplied; // Set only when the first attempt proves the swap cannot apply.
    bool ownsState = true; // A successor can retain the confirmed tip.
  };
  // Resolve an uncertain swap by reading and replaying identical bytes against
  // the same version. After a refusal only read. An unresolved outcome throws
  // and the candidate and its files must be retained.
  //
  // resumed: an earlier advance to the same tip gave up with outcomeUnknown.
  // Its request may still install the tip, so nothing this call sees
  // certifies that the swap cannot apply: it ends installed, fenced, failed
  // for good, or unknown again.
  //
  // versionsCovered: the tip's manifest is at or past the update version this
  // open started from, so Value::opens counts from it.
  [[nodiscard]] Advance advance(Directory& dir, std::string_view tip, const std::function<void()>& lostOwner = {},
      bool resumed = false, bool versionsCovered = false);

  // Set when the last advance threw because its retry budget ran out while
  // the outcome was still unknown: no observation settled it, and no
  // durability barrier, decode or conflict failed. The candidate may be
  // installed or not; the value and version still describe the state before
  // it, so advancing to the same tip again (resumed) resolves it.
  bool outcomeUnknown = false;
};
}
