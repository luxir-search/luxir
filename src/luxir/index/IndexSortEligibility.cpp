// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "IndexSortEligibility.h"
#include "IndexSortKeys.h"
#include "luxir/reader/OwnershipShape.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/Signal.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir {

// Count alone often proves that some populated row survives compaction.
bool hasLiveFieldValue(PostingsReader& reader, const DecodedFieldRecord& record, int32_t numLive,
                       std::function_ref<bool(int32_t)> isLive) {
  if (!numLive || !record.docsWithField) return false;
  if (record.docsWithField > reader.maxDoc() - numLive) return true;
  // Release this presence bitmap before planning the next contribution.
  OperationReadScope reads;
  ReadFrameBinding binding({&reads.scope, currentReadFrame.caller});
  Signal::emit("inspectFieldPresence", &reader, (void*)&record);
  DocsReader docs(reader, record);
  auto rows = docs.bitmapIterator();
  for (int32_t row = rows.next(); row != screaming::BitSet::END; row = rows.next()) {
    if (isLive(row)) return true;
  }
  return false;
}

// Only immediate root children need inspection: a live descendant necessarily
// has a live immediate ancestor. The caller pins this exact live generation.
IndexSortEligibility classifyIndexSort(SegmentCore& core, int32_t numLive, const IndexSortSpec& spec,
                                      std::function_ref<const LiveDocs&()> live) {
  IndexSortEligibility result;
  auto& root = core.rootReader();
  for (const auto& space : core.spaces().subspan(1)) {
    if (!space.maxDoc || !spaceParentPath(space.path).empty()) continue;
    if (numLive == root.maxDoc()) return {0, 0, true};
    Signal::emit("inspectRootOwnership", &core);
    OwnershipShape::Cursor cursor(*core.ownership(space.path));
    const auto& bits = live().bitset();
    for (int32_t doc = bits.nextSetBit(0, root.maxDoc()); doc < root.maxDoc();
         doc = bits.nextSetBit(doc + 1, root.maxDoc())) {
      auto family = cursor.seek(doc);
      if (family.end != family.first) return {0, 0, true};
    }
  }
  for (const auto& key : spec.keys) {
    auto* field = root.fieldInfo(key.field);
    if (field && hasLiveFieldValue(root, *field, numLive, [&](int32_t doc) { return live().bitset().get(doc); })) {
      if (bindIndexKey(field, key) != IndexKeyBinding::READABLE) break;
      result.populated |= 1u << result.prefix;
    }
    ++result.prefix;
  }
  return result;
}

} // namespace luxir
