// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermHeadsCache.h"

#include <tuple>

#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/SegmentTableCache.inl"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"

namespace luxir {

SegmentTableSize TermHeadsPolicy::estimatedBytes(const DecodedFieldRecord& field, int32_t) {
  // The exact size depends on runs of equal leading units. The builder
  // counts them once and keeps the result across refusals.
  uint64_t bytes = SegmentTableCache<TermHeadsPolicy>::BuildContext::tableOverhead
      + 64 + 16 * (uint64_t)field.indexedTotals().numTerms;
  return {bytes, bytes};
}

auto TermHeadsPolicy::build(SegmentTableCache<TermHeadsPolicy>::BuildContext& context,
                            PostingsReader& postings, const DecodedFieldRecord& record, int64_t width)
    -> SegmentTableCache<TermHeadsPolicy>::BuildContext::Result {
  if (context.cancelled()) return {};
  Signal::emit("termHeadsBuild");
  if (context.cancelled()) return {};
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  auto& file = postings.core().part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole().file();
  uint64_t window = TermsEnum::Scan::windowFor(ReadAdvice::dataCapacity(file), (uint64_t)width);
  auto addAll = [&](auto& to) {
    MemPool pool;
    TermsEnum terms(pool, postings, record, TermsEnum::Exact());
    TermsEnum::Scan scan(terms, window);
    while (terms.nextTerm(scan)) {
      to.add((std::string_view)terms.term());
      if (terms.ord() % 4096 == 0 && context.cancelled()) return false;
    }
    return true;
  };

  auto counted = context.previousSize();
  if (!counted && !addAll(counted.emplace())) return {};
  context.remember(*counted);
  auto size = context.tableOverhead + counted->tableBytes();
  auto bytes = context.reserve({size, size});
  if (!bytes) return {};
  TermHeads::Builder builder(*counted);
  if (!addAll(builder)) return {};
  return context.finish(builder.finish(), std::move(*bytes));
}

TermHeadsSearch::Found TermHeadsSearch::find(const IndexReader& reader, const Segment& segment,
                                             const DecodedFieldRecord& field, TermsEnum& te,
                                             const SimilarPattern& pattern) {
  auto* fields = reader.termHeads();
  int64_t terms = field.indexedTotals().numTerms;
  if (fields == nullptr || !TermHeads::helps(pattern)) return {};
  const auto& cache = fields->settings();
  if (!cache.suits(terms) || cache.limit() == 0) return {};
  int64_t lo = 0;
  int64_t hi = terms;
  if (!pattern.exactLead().empty()) {
    std::tie(lo, hi) = similar::termsWith(te, pattern.exactLead());
    if (hi - lo < cache.minTerms) return {};
  }

  double walk = (pattern.maxEdits() > 1 ? TermHeadsPolicy::twoEdits : 1)
      * std::sqrt((double)(hi - lo) / (double)terms);
  Found found;
  if (auto* data = search.find(*fields, reader, segment, field, walk)) found.heads = data->heads.within(lo, hi);
  return found;
}

template class SegmentTableCache<TermHeadsPolicy>;
template class SegmentTableFields<TermHeadsPolicy>;
template class SegmentTableSearch<TermHeadsPolicy>;

} // namespace luxir
