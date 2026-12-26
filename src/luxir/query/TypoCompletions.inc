// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The last range a membership reader filled for one alternative. Pricing can
// use the finished bits even though its cursor has never visited that range.
struct CompletionWindow {
  std::array<uint64_t, DocsEnumMeta::L1_DOCS / 64> bits;
  int32_t start, end;

  bool covers(int32_t first, int32_t last) const { return first >= start && last < end; }
  bool has(int32_t doc) const {
    size_t bit = (size_t)(doc - start);
    return (bits[bit >> 6] >> (bit & 63)) & 1;
  }
};
// Each use owns its cursor. Only exposed sets and other immutable expansion
// data are borrowed from the prefix supplier.
class CompletionDocs {
  Query::Scorer* scorer = nullptr;
  const DocSet* set = nullptr;
  const Query::ScorerPlan* resolved = nullptr;

public:
  CompletionDocs(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
                 const TypoWeight::Completion& completion, const Query::Demand& parent,
                 Query::SupplierExecutionMode mode) {
    auto* supplier = completion.source.scorerSupplier(pool, segment, mode);
    if (!supplier) return;
    auto demand = weight.demandFor(segment, parent, completion.first, completion.end);
    auto* plan = supplier->resolve(pool, supplier->makePlanContext(demand));
    scorer = plan->build(pool);
    set = supplier->exactDocSet();
    if (!set) set = plan->exactDocSet();
    if (!set) resolved = plan;
  }

  Query::Scorer* cursor() const { return scorer; }
  const DocSet* exactSet() const { return resolved ? resolved->exactDocSet() : set; }

  int32_t read(std::span<uint64_t> bits, int32_t base, int32_t from, int32_t to, int32_t maxDoc,
               CompletionWindow* saved, bool pair) {
    if (!scorer) return END;
    if (!saved && base == from) {
      scorer->fillWindowBits(bits, from, to);
    } else {
      std::array<uint64_t, DocsEnumMeta::L1_DOCS / 64> scratch;
      size_t n = (size_t)(to - from + 63) / 64;
      auto prefixBits = std::span(saved ? saved->bits : scratch).first(n);
      std::ranges::fill(prefixBits, 0);
      scorer->fillWindowBits(prefixBits, from, to);
      if (saved) {
        saved->start = from;
        saved->end = to;
      }
      size_t word = (size_t)(from - base) >> 6;
      int shift = (from - base) & 63;
      for (size_t i = 0; i < n; i++, word++) {
        bits[word] |= prefixBits[i] << shift;
        if (shift != 0 && word + 1 < bits.size()) bits[word + 1] |= prefixBits[i] >> (64 - shift);
      }
    }
    return to == maxDoc ? END : pair ? to : scorer->advanceWindow(to, to + 1);
  }

  void reset() {
    if (!scorer) return;
    assert(exactSet());
    scorer->reset();
  }
};

// Membership and pricing may share a set or a finished window. A price
// outside the window opens its own cursor, which never advances membership.
class CompletionState {
  const TypoWeight::Completion* alternative = nullptr;
  CompletionDocs* matching = nullptr;
  CompletionDocs* pricing = nullptr;
  CompletionWindow* last = nullptr;
  mutable const DocSet* gathered = nullptr;

public:
  void setAlternative(const TypoWeight::Completion& of) { alternative = &of; }

  const DocSet* exactSet() const {
    if (!gathered && matching) gathered = matching->exactSet();
    if (!gathered && pricing) gathered = pricing->exactSet();
    return gathered;
  }

  const BitDocSet* bitSet() const {
    auto* set = exactSet();
    return set && set->type == DocSet::BITSET ? (const BitDocSet*)set : nullptr;
  }

  const CompletionWindow* window() const { return last; }

  int32_t read(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
               const Query::Demand& demand, Query::SupplierExecutionMode mode,
               std::span<uint64_t> bits, int32_t base, int32_t from, int32_t to) {
    if (!matching) {
      matching = pool.make<CompletionDocs>(pool, weight, segment, *alternative, demand, mode);
      // Arrays can price candidates directly but have no words for Outlook.
      if (weight.needsScores() && matching->cursor() && !bitSet()) last = pool.make<CompletionWindow>();
    }
    int32_t next = matching->read(bits, base, from, to, segment.maxDoc(), last, !alternative->pairUpper.empty());
    if (last && bitSet()) last = nullptr;
    return next;
  }

  Query::Scorer* priceCursor(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
                             const TypoWeight::Completion& alternative, const Query::Demand& demand,
                             Query::SupplierExecutionMode mode) {
    if (!pricing) pricing = pool.make<CompletionDocs>(pool, weight, segment, alternative, demand, mode);
    return pricing->cursor();
  }

  void reset() {
    if (matching) matching->reset();
  }
};

using CompletionStates = std::span<CompletionState>;
