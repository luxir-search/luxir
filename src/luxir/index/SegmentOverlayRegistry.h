// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_index.hpp"
#include "luxir/api/luxir_types.hpp"
#include "luxir/reader/AuxReader.h"
#include "luxir/reader/OverlayKinds.h"
#include "luxir/store/Directory.h"
#include "luxir/store/ReadRound.h"
#include "luxir/util/ParamReader.h"

namespace luxir {

class PostingsReader;

// What a kind's maker may read. Valid only for the duration of the call.
struct SegmentOverlayContext {
  const ParamReader& params;  // the overlay's params from the schema
};

// One segment to build an overlay for: a merge's output, before it is published.
struct SegmentOverlayBuild {
  uint64_t segId;
  int32_t maxDoc;
  PostingsReader& segment;          // the segment's root reader; a read scope is bound
  std::vector<std::string> fields;  // the segment's physical fields the overlay covers, sorted, never empty
  Directory& dir;                   // where the overlay's files go
  // The name of the overlay's file `fnum`. Every file the overlay writes takes
  // its name from here; on a failed build they are abandoned.
  std::function<std::string(uint32_t fnum)> fileName;
};

struct SegmentOverlayOutput {
  std::vector<FileDescriptor> files;
  // Stored in the manifest entry (AuxIndexInfo.opaque_meta) and readable when
  // the overlay opens, with no I/O: keep it small.
  std::vector<std::byte> meta;
};

// A kind built from one schema definition's params.
class SegmentOverlayKind {
public:
  virtual ~SegmentOverlayKind() = default;
  // Writes the segment's overlay; nullopt means this segment needs none.
  // Throwing leaves the segment without the overlay; a later merge of it
  // tries again.
  virtual std::optional<SegmentOverlayOutput> build(const SegmentOverlayBuild& request) const = 0;
  // The params that decide what build() writes, as a JSON object, with
  // defaults filled in, so that spelling a default out rebuilds nothing.
  // Empty (the default) uses the authored params.
  virtual std::string canonicalParams() const { return {}; }
  // Part of the definition hash: bump it when build() writes something a
  // reader of the previous version cannot use. Every overlay of the kind is
  // then dropped at the next commit and rebuilt by later merges.
  virtual uint32_t version() const { return 1; }
};

struct SegmentOverlayKindInfo {
  using Maker = std::function<std::unique_ptr<SegmentOverlayKind>(const SegmentOverlayContext&)>;
  // Opens the reader from the overlay's files, which the snapshot already
  // opened, in manifest order. Submit the reads through `round` (require each
  // part, submit, wait, then view it); parts the reader does not copy or pin
  // in its own scope are released when the open returns. Throw
  // SegmentCorruptError for invalid bytes, which is rethrown naming the
  // segment: under ADVISORY the overlay then reads as absent for the life of
  // the snapshot, under REQUIRED every use fails. Returning null counts as
  // invalid bytes. Anything else it throws (a failed read) propagates, and the
  // next use opens again.
  using Open = std::function<std::shared_ptr<AuxReader>(std::span<const std::shared_ptr<InputFile>> files,
                                                        const api::AuxIndexInfo& entry, ReadRound& round)>;
  Maker maker;
  Open open;
  // ADVISORY: an overlay with invalid bytes reads as absent; REQUIRED fails its uses.
  OverlayPolicy policy = OverlayPolicy::ADVISORY;
  // The opened reader implements TermMembership, so term pruning consults it.
  // Requires ADVISORY: an overlay that cannot open or verify proves nothing.
  bool termMembership = false;
};

// One entry of a collection's segment_overlays whose kind is registered,
// owning its strings and the kind built from its params.
class SegmentOverlaySpec {
  std::pmr::monotonic_buffer_resource arena;

public:
  api::SegmentOverlayDef def;  // views into this spec
  std::unique_ptr<const SegmentOverlayKind> kind;
  // AuxIndexInfo.name of this overlay: "<kind>.<name>".
  std::string overlayName;
  // Hex hash of the canonical definition: kind, kind version, sorted fields
  // and sorted (or the kind's canonical) params. Recorded with each built
  // overlay (AuxIndexInfo.definition_hash); an overlay with another hash is
  // dropped at the next commit.
  std::string definitionHash;

  // Throws std::invalid_argument or ParamError for an invalid definition.
  SegmentOverlaySpec(const api::SegmentOverlayDef& source, const SegmentOverlayKindInfo& info);
  SegmentOverlaySpec(const SegmentOverlaySpec&) = delete;
  SegmentOverlaySpec& operator=(const SegmentOverlaySpec&) = delete;

  // The physical fields of `segment` this overlay covers, sorted.
  std::vector<std::string> resolveFields(PostingsReader& segment) const;
};

// AuxIndexInfo.name of the overlay a definition names: "<kind>.<name>".
std::string segmentOverlayName(const api::SegmentOverlayDef& def);

// Overlay kinds registered by plugins. Each kind is also a row of the overlay
// kind table (OverlayKinds.h), which is how readers open it. Filled during
// startup (initPlugins), then frozen.
class SegmentOverlayRegistry {
  // std::map: a row points at its node's key and value, which never move.
  std::map<std::string, SegmentOverlayKindInfo, std::less<>> kinds;
  bool isFrozen = false;

public:
  static SegmentOverlayRegistry& global();

  // Throws std::invalid_argument on a bad or duplicate name (built-in kinds
  // and their overlay name spaces, such as "vec", included), std::logic_error
  // after the freeze. Names are [a-z0-9_]+. Only the global registry's kinds
  // become rows of the kind table; another registry (tests) only checks them.
  void add(std::string kind, SegmentOverlayKindInfo info);
  const SegmentOverlayKindInfo* find(std::string_view kind) const;

  // Checks a schema entry (name, kind, fields, params) and builds it. Throws
  // std::invalid_argument (ParamError for params) when it is invalid,
  // naming the registered kinds when the kind is unknown.
  std::shared_ptr<const SegmentOverlaySpec> make(const api::SegmentOverlayDef& def) const;

  // Sorted.
  std::vector<std::string> names() const;
  bool frozen() const { return isFrozen; }
  void freeze() { isFrozen = true; }
};

}  // namespace luxir
