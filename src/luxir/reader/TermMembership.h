// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string_view>

namespace luxir {

// An overlay's proof that a term is not in a segment's dictionary. It decides
// that a segment holds no document for the term without the segment's data
// being opened, so a wrong "absent" loses results: an implementation must
// cover every dictionary term of every field it claims, deleted documents
// included, and answer false whenever it is not certain. Its kind registers
// with SegmentOverlayKindInfo::termMembership, which needs the ADVISORY policy:
// an overlay that cannot open proves nothing.
class TermMembership {
public:
  virtual ~TermMembership() = default;

  // True only if `term`, in its dictionary form (long terms already fitted),
  // is absent from `physicalField` in this segment. May read only the
  // overlay's own bytes, synchronously, on the planning thread: probes are
  // not part of a request's staged read rounds. An uncovered field, a failed
  // read or a checksum mismatch answers false.
  virtual bool provesAbsent(std::string_view physicalField, std::string_view term) const noexcept = 0;

  // Names the proof in explain and profile notes.
  virtual std::string_view label() const noexcept = 0;
};

}  // namespace luxir
