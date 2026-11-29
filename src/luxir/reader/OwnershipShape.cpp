// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/ReadAdvice.h"
#include "OwnershipShape.h"
#include "SegmentCore.h"
#include "luxir/store/ReadRound.h"

#include <stdexcept>

namespace luxir {
OwnershipShape::OwnershipShape(SegmentCore& core, const OwnershipDescriptor& descriptor,
                               int32_t parentCount, int32_t childCount, std::span<const ReadPart> advisory)
    : reads(ReadRole::PERSISTENT), nParents(parentCount), nChildren(childCount) {
  std::array<field_parts::Slice, 2> parts{descriptor.ends, descriptor.owners};
  bool cached = !advisory.empty();
  for (size_t i = 0; i < parts.size(); ++i) {
    if (!parts[i]) continue;
    const auto& base = core.files[parts[i].location.filenum()];
    files[i] = base.file;
    cached |= !ReadAdvice::isDirect(*base.file);
  }
  std::array<ReadView, 2> views;
  auto part = [&](size_t i) {
    return ReadPart(*files[i], parts[i].location.offset(), parts[i].bytes, PartKind::COLUMN_INDEX).whole();
  };
  if (cached) {
    ReadRound round(reads.scope);
    std::array<size_t, 2> slots{};
    for (size_t i = 0; i < parts.size(); ++i) if (parts[i]) slots[i] = round.require(part(i));
    for (const auto& advice : advisory) round.advise(advice.whole());
    round.submit();
    round.wait();
    for (size_t i = 0; i < parts.size(); ++i) {
      if (!parts[i]) continue;
      if (!round.ok(slots[i])) std::rethrow_exception(round.error(slots[i]));
      views[i] = round.view(slots[i]);
    }
    round.adopt();
  } else {
    for (size_t i = 0; i < parts.size(); ++i) if (parts[i]) views[i] = reads.scope.pin(part(i));
  }
  SegmentReadContext endsContext{&core, PackedTerm(nullptr), descriptor.ends.location.filenum()};
  ends = MonoReader(views[0], parentCount, endsContext);
  auto firstEnd = nParents ? ends.checkedValueAt(0, endsContext) : 0;
  if (nParents == 0 ? nChildren != 0
      : firstEnd < 0 || firstEnd > nChildren || ends.checkedValueAt(nParents - 1, endsContext) != nChildren) {
    endsContext.invalid("ownership ends do not cover the child space");
  }
  if (descriptor.owners) {
    SegmentReadContext ownersContext{&core, PackedTerm(nullptr), descriptor.owners.location.filenum()};
    owners = MonoReader(views[1], childCount, ownersContext);
    if (nChildren > 0) {
      auto first = owners.checkedValueAt(0, ownersContext);
      auto last = owners.checkedValueAt(nChildren - 1, ownersContext);
      if (first < 0 || first >= nParents || last < 0 || last >= nParents) {
        ownersContext.invalid("ownership reverse map exceeds the parent space");
      }
    }
  }
}

} // namespace luxir
