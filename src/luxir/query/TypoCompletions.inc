// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

using WindowBits = std::array<uint64_t, DocsEnumMeta::L1_DOCS / 64>;

// The first document of a window at or behind another one, or to.
int32_t nextIn(const WindowBits& bits, int32_t base, int32_t doc, int32_t to) {
  if (doc >= to) return to;
  size_t word = (size_t)(doc - base) >> 6;
  uint64_t found = bits[word] & ~0ULL << ((doc - base) & 63);
  for (size_t last = (size_t)(to - 1 - base) >> 6; found == 0; found = bits[++word]) if (word == last) return to;
  return std::min(to, base + (int32_t)(word * 64) + std::countr_zero(found));
}

// The last range a membership reader filled for one alternative. Pricing can
// use the finished bits even though its cursor has never visited that range.
struct CompletionWindow {
  WindowBits bits;
  int32_t base = -1;             // of the bits
  int32_t start = -1, end = -1;  // that were read

  bool covers(int32_t first, int32_t last) const { return first >= start && last < end; }
  bool has(int32_t doc) const {
    size_t bit = (size_t)(doc - base);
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
    auto* supplier = completion.source->scorerSupplier(pool, segment, mode);
    if (!supplier) return;
    auto demand = weight.demandFor(segment, parent, completion.first, completion.end);
    auto* plan = supplier->resolve(pool, supplier->makePlanContext(demand));
    scorer = plan->build(pool);
    set = supplier->exactDocSet();
    if (!set) set = plan->exactDocSet();
    if (!set) resolved = plan;
  }

  // Of a split, once they are known.
  CompletionDocs(MemPool& pool, IndexReader::Segment& segment, DocSet* docs)
      : scorer(QueryPrep::createDocSetScorer(pool, docs, segment)), set(docs) {}

  Query::Scorer* cursor() const { return scorer; }
  const DocSet* exactSet() const { return resolved ? resolved->exactDocSet() : set; }

  int32_t read(std::span<uint64_t> bits, int32_t base, int32_t from, int32_t to, int32_t maxDoc,
               CompletionWindow* saved) {
    if (!scorer) return END;
    if (!saved && base == from) {
      scorer->fillWindowBits(bits, from, to);
    } else {
      WindowBits scratch;
      size_t n = (size_t)(to - from + 63) / 64;
      auto prefixBits = std::span(saved ? saved->bits : scratch).first(n);
      std::ranges::fill(prefixBits, 0);
      scorer->fillWindowBits(prefixBits, from, to);
      if (saved) {
        saved->base = saved->start = from;
        saved->end = to;
      }
      size_t word = (size_t)(from - base) >> 6;
      int shift = (from - base) & 63;
      for (size_t i = 0; i < n; i++, word++) {
        bits[word] |= prefixBits[i] << shift;
        if (shift != 0 && word + 1 < bits.size()) bits[word + 1] |= prefixBits[i] >> (64 - shift);
      }
    }
    return to == maxDoc ? END : scorer->advanceWindow(to, to + 1);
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
  // Of a split. Whoever matches window by window, and whoever asks for some documents, reads
  // on from where he was.
  PrefixPair::Reader* windows = nullptr;
  PrefixPair::Reader* some = nullptr;

  PrefixPair::Reader* open(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const Query::Demand& demand) {
    return alternative->split->open(pool, segment, weight.demandFor(segment, demand, alternative->first, alternative->end));
  }

  // The runs of a window add up.
  void readWindow(MemPool& pool, std::span<uint64_t> bits, int32_t base, int32_t from, int32_t to, const WindowBits* possible) {
    if (!last) last = pool.make<CompletionWindow>();
    if (last->base != base) {
      last->bits.fill(0);
      last->base = base;
      last->start = from;
    }
    last->end = to;
    windows->read(from, to, [&](int32_t doc) { return possible ? nextIn(*possible, base, doc, to) : doc; }, [&](int32_t doc) {
      size_t bit = (size_t)(doc - base);
      bits[bit >> 6] |= 1ULL << (bit & 63);
      last->bits[bit >> 6] |= 1ULL << (bit & 63);
    });
  }

public:
  // The documents of a split are known if all were counted.
  void begin(const TypoWeight::Completion& of, const DocSet* known) {
    alternative = &of;
    gathered = known;
  }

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
  // Of a split that is read window by window, only the last one is known.
  bool inWindows() const { return windows && !matching; }

  // Of a split only what is possible is read, if that is given, and at most the documents that
  // have one of so many leading places.
  int32_t read(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
               const Query::Demand& demand, Query::SupplierExecutionMode mode,
               std::span<uint64_t> bits, int32_t base, int32_t from, int32_t to,
               const WindowBits* possible, size_t leads) {
    if (!matching) {
      if (!alternative->split) {
        matching = pool.make<CompletionDocs>(pool, weight, segment, *alternative, demand, mode);
      } else {
        if (!windows && !(windows = open(pool, weight, segment, demand))) return END;
        DocSet* set = windows->settle(leads);
        if (!set) {
          readWindow(pool, bits, base, from, to, possible);
          return to == segment.maxDoc() ? END : to;
        }
        matching = pool.make<CompletionDocs>(pool, segment, set);
      }
      // Arrays can price candidates directly but have no words for Outlook.
      if (weight.needsScores() && matching->cursor() && !bitSet()) {
        if (!last) last = pool.make<CompletionWindow>();
      }
    }
    int32_t next = matching->read(bits, base, from, to, segment.maxDoc(), last);
    if (last && bitSet()) last = nullptr;
    return next;
  }

  // The documents to read the positions of a split in: those that have the rarest other word, too.
  // Empty if they are not known and not worth to be found first.
  std::span<const int32_t> forPositions(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
                                        const Query::Demand& demand) {
    const DocSet* set = exactSet();
    if (!set && (some || (some = open(pool, weight, segment, demand)))) set = some->within(1);
    if (!set || set->type != DocSet::ARRAY) return {};
    auto docs = ((const ArrDocSet*)set)->docs();
    auto& domain = *alternative->split->domain;
    const int64_t lists = alternative->split->counted.segments[(size_t)segment.ord].size.ends.sum;
    if (domain.most(segment, 1) >= std::min<int64_t>(lists, segment.maxDoc())) return docs;
    auto* others = domain.docs(segment, 1);
    if (!others) return docs;
    auto both = pool.make_span<int32_t>(docs.size());
    size_t count = 0;
    DocSetProbe(others).intersect(docs, [&](int32_t doc, int32_t) { both[count++] = doc; });
    return both.first(count);
  }

  // Calls fn(document, index) for those of some documents that have a split, further on each time.
  template<class Fn>
  void find(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const Query::Demand& demand,
            std::span<const int32_t> docs, Fn&& fn) {
    if (!some && !(some = open(pool, weight, segment, demand))) return;
    if ((gathered = some->settle(Paths(weight.getQuery()).omissible() + 1))) {
      DocSetProbe(gathered).intersect(docs, fn);
      return;
    }
    const int32_t* at = docs.data();
    const int32_t* end = at + docs.size();
    some->read(docs.front(), docs.back() + 1, [&](int32_t doc) {
      at = screaming::gallopLowerBound(at, end, doc);
      return at == end ? END : *at;
    }, [&, next = docs.data()](int32_t doc) mutable {
      next = screaming::gallopLowerBound(next, end, doc);
      fn(doc, (int32_t)(next - docs.data()));
    });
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

// Of a scorer or whoever else reads a segment on his own, by slot.
CompletionStates completionStates(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment) {
  auto states = pool.make_span_zeroed<CompletionState>(weight.getCompletions());
  if (states.empty()) return states;
  for (const auto& edge : weight.getEdges()) {
    for (const auto& a : edge.alternatives) {
      if (a.completion) states[a.completion->slot].begin(*a.completion, a.docs(segment.ord));
    }
  }
  return states;
}
