// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Shares the text readers and their row/edge maxima. Positional state lives
// only in this policy; none is placed in the ordinary scorer or price rows.
class ProximityPrices : public Prices {
  friend class TextCeilings;
  static constexpr int32_t NONE = -1;
  using Ids = std::array<int32_t, BATCH>;

  struct HitMask {
    static_assert(BATCH == 128);
    std::array<uint64_t, 2> words = {};
    void set(size_t at) { words[at >> 6] |= 1ull << (at & 63); }
    bool test(size_t at) const { return (words[at >> 6] >> (at & 63)) & 1; }
  };
  struct Hits {
    HitMask docs;
    HitMask exact;
  };
  struct EdgePrices {
    Floats text;
    Ids witness;
  };
  struct Bound {
    float sum = NO_MATCH;
    float last = 0.0f;
    float links = 0.0f;
    float literal = NO_MATCH;
  };
  struct SlotBound {
    TypedLayout::Word geometry;
    size_t begin;
    size_t end;
    float price = 0.0f;
    float literal = NO_MATCH;
    bool wideLiteral = false;
    bool present() const { return begin != end; }
  };
  struct Prefix {
    float text;
    int32_t changes;
    int32_t firstSplit;
    int32_t edge;
  };
  struct Probe {
    float coarse = std::numeric_limits<float>::infinity();
    bool considered = false;
    bool readPositions = false;
    bool singleton = false;
    bool saved = false;

    bool cuts(float bound, float floor) {
      if (!(bound < floor)) return false;
      saved |= bound >= coarse;
      return true;
    }
  };
  struct Original {
    std::span<const int32_t> path;
    std::span<const int32_t> fields;
  };
  struct Field {
    ClosenessSource* source = nullptr;
    const NormsReader* norms = nullptr;
    ValueIntervals<>* ends = nullptr;
    std::optional<NormsReader::Iterator> lengths = {};
    float factor = 0.0f;
    closeness::RunShares shares;
    int32_t doc = -1;
    int32_t norm = 0;

    int32_t length(int32_t target) {
      if (doc == target) return norm;
      doc = target;
      if (lengths) {
        lengths->advance(target);
        norm = lengths->value();
      }
      return norm;
    }
  };

  enum class Form { PLAIN, TERM, PREFIX };

  struct OnePlaceTerm {
    float text;
    float bonus;
    float highest = NO_MATCH;
    uint8_t lanes;
    uint8_t minNorm;
    Form form;
    const TermsEnum::PostingsState* spelling = nullptr;
    DocsOnlyEnum* literal = nullptr;
    Matches::Bits* literalDocs = nullptr;
    int64_t wholeEnd = 0;
    bool lead = false;
  };

  struct PlacePrices {
    Floats unit;
    Floats text;
  };

  struct PlaceOffer {
    uint64_t docs;
    float price;
    uint8_t lanes;
    int32_t endTerm = -1;
  };

  struct PlaceLook {
    std::span<PlacePrices> prices;
    std::span<PlaceOffer> texts;
    std::span<PlaceOffer> bonuses;
  };

  struct Shares {
    std::array<float, 256> any;
    std::array<float, 256> literal;
  };

  struct ReadingPath {
    std::span<const int32_t> straight;
    std::span<const int32_t> joins;
    Shares* shares = nullptr;
    HitMask joined;
    Floats text;
  };

  const ProximityPlan& plan;
  std::span<const ProximityPlan::Alternative*> labels;
  std::span<Hits> matches;
  std::span<Ids> rowWitness;
  std::span<EdgePrices> edgePrices;  // lane-major
  std::span<Field> fields;
  std::span<Prefix> prefixes;
  std::span<Bound> boundStates;
  std::span<Floats> boundValues;
  std::span<Floats> boundLiterals;
  float mostFieldFactor = 0.0f;
  std::array<float, 2> mostWhole = {};
  std::span<OnePlaceTerm> onePlace;
  PlaceLook* placeLook = nullptr;
  size_t placeMasks = 0;
  std::span<const Original> originals;
  std::vector<int32_t, MemPool::allocator<int32_t>>& chosen;
  std::vector<int32_t, MemPool::allocator<int32_t>>& challenger;
  std::vector<int32_t, MemPool::allocator<int32_t>>& incumbent;
  std::vector<ClosenessSlot, MemPool::allocator<ClosenessSlot>>& slots;
  std::vector<ClosenessSource::Places*, MemPool::allocator<ClosenessSource::Places*>>& occurrences;
  std::vector<PricedClosenessLabel, MemPool::allocator<PricedClosenessLabel>>& priced;
  std::vector<SlotBound, MemPool::allocator<SlotBound>>& slotBounds;
  std::vector<ClosenessPlace::Kind, MemPool::allocator<ClosenessPlace::Kind>>& singleKinds;
  std::vector<ClosenessState, MemPool::allocator<ClosenessState>>& kernel;
  std::vector<float, MemPool::allocator<float>>& leads;
  std::span<const int32_t> batchDocs;
  std::span<const int32_t> parentCandidates;
  std::vector<float, MemPool::allocator<float>>& candidateScores;
  float batchFloor = 0.0f;
  std::span<const int32_t> pathMask;
  std::span<ReadingPath> readingPaths;
  std::span<int32_t> batchEnds;
  bool fixedPath = false;
  bool oneRun = false;
  HitMask beforeFacts;
  ClosenessLabel exactLabel;

  auto partKey(int32_t term) const {
    const auto& label = *labels[(size_t)term];
    const auto& spelling = *label.spelling;
    return std::tuple(label.changes, spelling.kind != Spelling::Kind::SPLIT,
                      spelling.term, spelling.second, terms[(size_t)term].alternative->field, term);
  }

  bool better(int32_t term, int32_t previous) const {
    return previous == NONE || partKey(term) < partKey(previous);
  }

  template<bool Witness>
  struct Capture {
    ProximityPrices& prices;
    size_t lane;
    EdgePrices* current = nullptr;
    Floats best;

    void begin(const Edge& edge, size_t n) {
      if constexpr (!Witness) return;
      current = &prices.edgePrices[lane * prices.edges.size() + (size_t)(&edge - prices.edges.data())];
      std::fill_n(current->witness.begin(), n, NONE);
      std::fill_n(best.begin(), n, NO_MATCH);
    }

    void hit(size_t row, size_t term, int32_t at, float price, float previous, bool exact) {
      prices.matches[term].docs.set((size_t)at);
      if (exact) prices.matches[term].exact.set((size_t)at);
      if constexpr (!Witness) return;
      auto& witness = prices.rowWitness[row][(size_t)at];
      if (price > previous || (price == previous && prices.better((int32_t)term, witness))) witness = (int32_t)term;
    }

    void seen(size_t row, size_t at, float price) {
      if constexpr (!Witness) return;
      if (price == NO_MATCH) return;
      auto term = prices.rowWitness[row][at];
      auto& to = current->witness[at];
      if (price > best[at] || (price == best[at] && prices.better(term, to))) {
        best[at] = price;
        to = term;
      }
    }
  };

  struct BoundCapture {
    ProximityPrices& prices;
    Floats* value = nullptr;
    size_t edge = 0;
    std::span<const Floats> units;
    std::span<const Floats> literal;
    void begin(const Edge& from, size_t n) {
      edge = (size_t)(&from - prices.edges.data());
      value = &prices.boundValues[edge];
      std::fill_n(value->begin(), n, 0.0f);
      if (!literal.empty()) std::fill_n(prices.boundLiterals[edge].begin(), n, NO_MATCH);
    }
    void hit(size_t, size_t, int32_t, float, float, bool) {}
    void seen(size_t row, size_t at, float price) {
      size_t field = (size_t)prices.rows[row].field;
      if (prices.fields[field].factor > 0.0f && prices.plan.edges[edge].geometry[field].run >= 0) {
        (*value)[at] = std::max((*value)[at], units.empty() ? price : units[row][at]);
        if (!literal.empty()) {
          auto& best = prices.boundLiterals[edge][at];
          best = std::max(best, literal[row][at]);
        }
      }
    }
  };

  float positionalLimit(std::span<const EdgePrices> text, size_t at, bool coupled, bool oneToken) {
    if (oneToken && oneRun) {
      // Stacks still use multiple tokens. A shared term in two slots can
      // stand at only one position, so it earns neither a link nor an
      // aligned run. A join covering the whole run is one slot.
      float standalone = 0.0f;
      float literal = 0.0f;
      for (size_t e = 0; e < edges.size(); ++e) {
        if (edges[e].first == 0 && (size_t)edges[e].places == paths.places()
            && text[e].text[at] != NO_MATCH) {
          standalone = std::max(standalone, boundValues[e][at]);
          literal = std::max(literal, boundLiterals[e][at]);
        }
      }
      const auto& shares = fields[0].shares.single;
      float upper = std::max(times(shares.start, standalone), times(shares.whole, literal));
      return closeness::total(plan.weight, mostFieldFactor, upper);
    }
    struct Ops {
      ProximityPrices& scorer;
      std::span<const EdgePrices> text;
      size_t at;
      bool literals;
      float value = 0.0f;
      float literal = NO_MATCH;
      bool rootEdge = false;
      void begin(Bound& cell, bool root) {
        cell = {root ? 0.0f : NO_MATCH, 0.0f, 0.0f, root ? 0.0f : NO_MATCH};
      }
      void join(Bound&, const Bound&) {}
      bool open(const Edge& edge) {
        size_t e = (size_t)(&edge - scorer.edges.data());
        value = scorer.boundValues[e][at];
        if (literals) literal = scorer.boundLiterals[e][at];
        rootEdge = edge.first == 0;
        return text[e].text[at] != NO_MATCH;
      }
      void take(Bound& to, const Bound& from) {
        if (from.sum == NO_MATCH) return;
        to.sum = std::max(to.sum, roundedClauseScore(from.sum + value));
        to.last = std::max(to.last, value);
        float link = rootEdge ? 0.0f
            : closeness::link(from.last, value);
        to.links = std::max(to.links, roundedClauseScore(from.links + link));
        if (literal != NO_MATCH && from.literal != NO_MATCH) {
          to.literal = std::max(to.literal, roundedClauseScore(from.literal + literal));
        }
      }
    };
    const auto last = followPaths(paths, PathStates(paths.places(), 0, true), boundStates,
                                  std::span<const Edge>(edges), Ops{*this, text, at, coupled && oneRun})[0];
    if (last.sum == NO_MATCH) return 0.0f;
    if (!std::isfinite(last.sum) || !std::isfinite(last.links)) return std::numeric_limits<float>::infinity();
    bool many = paths.places() > 1;
    float aligned;
    if (coupled && oneRun) {
      const auto& shares = fields[0].shares.forRun(many);
      aligned = times(shares.start, last.sum);
      if (last.literal != NO_MATCH) aligned = std::max(aligned, times(shares.whole, last.literal));
    } else {
      aligned = times(mostWhole[many], last.sum);
    }
    return closeness::total(plan.weight, mostFieldFactor, std::max(many ? last.links : 0.0f, aligned));
  }

  void boundRows(uint32_t wanted, std::span<Floats> limits, size_t n, std::span<const uint8_t> codes = {}) {
    for (auto& limit : limits) std::fill_n(limit.begin(), n, NO_MATCH);
    for (auto& best : parts) std::fill_n(best.begin(), n, NO_MATCH);
    bool all = paths.all();
    bool mixed = (wanted >> wholes()) != 0;
    Floats optionalBonus;
    std::fill_n(optionalBonus.begin(), n, 0.0f);
    BoundCapture capture{.prices = *this, .units = {}, .literal = {}};
    if (!codes.empty()) {
      capture.units = joint->units;
      if (oneRun) capture.literal = joint->literalUnits;
    }
    for (size_t l = 0; l < lanes.size(); ++l) {
      bool complete = all && (wanted >> l & 1);
      if (!complete && !mixed) continue;
      auto text = edgePrices.subspan(l * edges.size(), edges.size());
      for (size_t e = 0; e < edges.size(); ++e) {
        if (scoreEdge(edges[e], l, nullptr, n, capture)) {
          std::copy_n(part.begin(), n, text[e].text.begin());
          if (mixed) raisePart(e, l, n);
        } else {
          std::fill_n(text[e].text.begin(), n, NO_MATCH);
        }
      }
      if (!complete && all) continue;
      if (complete) {
        scoreComplete(limits[l].data(), n, [&](const Edge& edge) {
          return &text[(size_t)(&edge - edges.data())].text;
        });
      }
      for (size_t i = 0; i < n; ++i) {
        if (all && limits[l][i] == NO_MATCH) continue;
        float bonus = positionalLimit(text, i, !codes.empty(), !codes.empty() && codes[i] == 1);
        if (all) {
          limits[l][i] = closeness::completeScore(limits[l][i], lanes[l].factor, bonus);
        } else {
          optionalBonus[i] = std::max(optionalBonus[i], times(lanes[l].factor, bonus));
        }
      }
    }
    if (!mixed) return;
    if (!all) {
      scoreEnough(limits[0].data(), n);
      for (size_t i = 0; i < n; ++i) {
        if (limits[0][i] != NO_MATCH) limits[0][i] = roundedClauseScore(limits[0][i] + optionalBonus[i]);
      }
      return;
    }
    limitLacking(limits, n);
  }

  // In the segment, from what the rows have there.
  void boundAll() {
    std::array<Floats, std::tuple_size_v<Limits>> all;
    boundRows((1u << limits()) - 1, std::span(all).first(limits()), 1);
    setHighest(std::span(all).first(limits()));
  }

  void walk(int32_t end, auto& into) const {
    while (end > 0) {
      int32_t edge = prefixes[(size_t)end].edge;
      assert(edge >= 0);
      into.push_back(edge);
      end = edges[(size_t)edge].first;
    }
  }

  bool prefer(int32_t candidate, int32_t old, std::span<const EdgePrices> prices, size_t doc) {
    challenger.clear();
    incumbent.clear();
    challenger.push_back(candidate);
    incumbent.push_back(old);
    walk(edges[(size_t)candidate].first, challenger);
    walk(edges[(size_t)old].first, incumbent);
    auto term = [&](int32_t edge) { return prices[(size_t)edge].witness[doc]; };
    auto bytes = [&](int32_t edge) {
      const auto& label = *labels[(size_t)term(edge)]->spelling;
      return std::pair(label.term, label.second);
    };
    auto fields = [&](int32_t edge) { return terms[(size_t)term(edge)].alternative->field; };
    // Both histories are reversed by walk. Compare in typed order.
    auto a = challenger | std::views::reverse;
    auto b = incumbent | std::views::reverse;
    if (!std::ranges::equal(a, b, {}, bytes, bytes)) return std::ranges::lexicographical_compare(a, b, {}, bytes, bytes);
    if (!std::ranges::equal(a, b, {}, fields, fields)) {
      return std::ranges::lexicographical_compare(a, b, {}, fields, fields);
    }
    return std::ranges::lexicographical_compare(a, b);
  }

  float choose(std::span<const EdgePrices> prices, size_t doc) {
    if (edges.size() == 1 && (size_t)edges.front().places == paths.places()) {
      float text = prices.front().text[doc];
      chosen.clear();
      if (text != NO_MATCH) chosen.push_back(0);
      return text;
    }
    struct Ops {
      ProximityPrices& owner;
      std::span<const EdgePrices> prices;
      size_t doc;
      int32_t edge = NONE;
      float price = NO_MATCH;

      void begin(Prefix& to, bool root) {
        to = {root ? 0.0f : NO_MATCH, 0, INT32_MAX, NONE};
      }
      void join(Prefix&, const Prefix&) {}
      bool open(const Edge& pathEdge) {
        edge = (int32_t)(&pathEdge - owner.edges.data());
        price = prices[(size_t)edge].text[doc];
        return price != NO_MATCH;
      }
      void take(Prefix& to, const Prefix& from) {
        if (from.text == NO_MATCH) return;
        float text = roundedClauseScore(from.text + price);
        if (text < to.text) return;
        const auto& label = *owner.labels[(size_t)prices[(size_t)edge].witness[doc]];
        int32_t changes = from.changes + label.changes;
        int32_t split = label.spelling->kind == Spelling::Kind::SPLIT
            ? std::min(from.firstSplit, owner.edges[(size_t)edge].first) : from.firstSplit;
        auto ties = std::pair(changes, split);
        auto before = std::pair(to.changes, to.firstSplit);
        if (text > to.text || ties < before || (ties == before && owner.prefer(edge, to.edge, prices, doc))) {
          to = {text, changes, split, edge};
        }
      }
    };
    Paths trace = paths;
    trace.rows = paths.places() + 1;  // Freeze the winning predecessor at every boundary.
    auto last = followPaths(trace, PathStates(paths.places(), 0, true), prefixes,
                            std::span<const Edge>(edges), Ops{*this, prices, doc});
    chosen.clear();
    if (last[0].text != NO_MATCH) {
      walk((int32_t)paths.places(), chosen);
      std::ranges::reverse(chosen);
    }
    return last[0].text;
  }

  bool hasOriginal(size_t edge, int32_t field, size_t lane, size_t doc) const {
    for (size_t r = edges[edge].begin; r < edges[edge].end; ++r) {
      const auto& row = rows[r];
      if (row.field != field || !(row.lanes >> lane & 1)) continue;
      for (size_t t = row.begin; t < row.end; ++t) {
        if (labels[t]->original && matches[t].docs.test(doc) && matches[t].exact.test(doc)) return true;
      }
    }
    return false;
  }

  // Every path that can receive a positional bonus covers every typed place.
  // A place covered by finite term lists can anchor that path even if it is
  // far from the begun word, or occurs in another field. The documents of a
  // split are read if it is part of the anchor. Elsewhere its rarest word is
  // sufficient for this superset.
  std::span<const int32_t> sparsePathMask(int64_t candidateBudget) {
    if (!pathMask.empty()) return pathMask.size() <= (size_t)candidateBudget ? pathMask : std::span<const int32_t>{};
    if (paths.places() < 2 || candidateBudget <= 0) return {};
    auto ceiling = candidateBudget + 1;
    std::vector<int64_t> costs(paths.places());
    auto anchor = [](const TypoWeight::Alternative& alternative) {
      if (alternative.phrase || (alternative.completion && !alternative.completion->pairUpper.empty())) {
        return alternative.halves[0];
      }
      return alternative.completion ? nullptr : alternative.info;
    };
    auto visit = [&](const Edge& edge, auto&& term) {
      for (size_t r = edge.begin; r < edge.end; ++r) {
        for (size_t t = rows[r].begin; t < rows[r].end; ++t) term(anchor(*terms[t].alternative), *terms[t].alternative);
      }
    };
    ReadRequestPoll poll;
    for (const auto& edge : edges) {
      poll();
      int64_t count = 0;
      visit(edge, [&](const CachedTermInfo* info, const TypoWeight::Alternative& a) {
        auto* docs = a.docs(segment.ord);
        if (!info) count = ceiling;
        else count = std::min(ceiling, count + (docs ? docs->card() : info->docFreq(segment.ord)));
      });
      for (int32_t place = edge.first; place < edge.first + edge.places; ++place) {
        auto& cost = costs[(size_t)place];
        cost = std::min(ceiling, cost + count);
      }
    }
    auto at = std::ranges::min_element(costs);
    if (*at == ceiling || *at == 0) return {};
    auto place = (int32_t)(at - costs.begin());
    std::vector<const TermsEnum::PostingsState*> postings;
    std::vector<const TypoWeight::Alternative*> splits;
    auto collect = [&](int32_t place, bool anchors) {
      postings.clear();
      bool finite = true;
      for (const auto& edge : edges) {
        poll();
        if (edge.first > place || edge.first + edge.places <= place) continue;
        visit(edge, [&](const CachedTermInfo* info, const TypoWeight::Alternative& a) {
          if (!info) finite = false;
          else if (anchors && (a.phrase || a.docs(segment.ord))) splits.push_back(&a);
          else if (const auto* state = info->docsState((size_t)segment.ord)) postings.push_back(state);
        });
      }
      return finite;
    };
    if (!collect(place, true)) return {};
    auto docs = gatherPositionMask(postings, splits);

    // The other places can reject most of this set. Probe only these
    // candidates, using postings that are independent of the text cursors.
    auto retained = pool.make_span<uint8_t>(docs.size());
    for (int32_t other = 0; other < (int32_t)costs.size() && !docs.empty(); ++other) {
      if (other == place || !collect(other, false) || postings.size() > docs.size()) continue;
      auto hits = retained.first(docs.size());
      std::ranges::fill(hits, 0);
      for (const auto* state : postings) {
        DocsOnlyEnum term(*state);
        for (size_t i = 0; i < docs.size();) {
          poll();
          if (hits[i]) { ++i; continue; }
          auto doc = term.advance(docs[i]);
          i = (size_t)(screaming::gallopLowerBound(docs.data() + i, docs.data() + docs.size(), doc) - docs.data());
          if (i < docs.size() && docs[i] == doc) hits[i++] = 1;
        }
      }
      size_t kept = 0;
      for (size_t i = 0; i < docs.size(); ++i) {
        if (hits[i]) docs[kept++] = docs[i];
      }
      docs = docs.first(kept);
    }
    return pathMask = docs;
  }

  std::span<int32_t> gatherPositionMask(std::span<const TermsEnum::PostingsState* const> postings,
                                        std::span<const TypoWeight::Alternative* const> splits) {
    ReadRequestPoll check;
    MemPool scratch(pool.upstream_resource());
    auto bits = scratch.make_span_zeroed<uint64_t>(((size_t)segment.maxDoc() + 63) / 64);
    for (const auto* state : postings) {
      check();
      gatherUnionPostings(*state, bits, segment.maxDoc());
    }
    for (const auto* split : splits) {
      check();
      if (auto* docs = split->docs(segment.ord)) {
        docs->forEach([&](int32_t doc) LUXIR_INLINE { bits[(size_t)doc >> 6] |= 1ULL << (doc & 63); });
        continue;
      }
      auto* pairs = (PhraseQuery::AnyScorer*)split->phrase->createScorer(scratch, segment);
      if (pairs) pairs->membershipScan(0, segment.maxDoc(), bits.data(), 0);
    }
    size_t count = 0;
    for (uint64_t word : bits) count += std::popcount(word);
    auto mask = pool.make_span<int32_t>(count);
    size_t at = 0;
    for (size_t word = 0; word < bits.size(); ++word) {
      check();
      for (uint64_t hit = bits[word]; hit; hit &= hit - 1) {
        int32_t doc = (int32_t)(word * 64 + std::countr_zero(hit));
        mask[at++] = doc;
      }
    }
    return mask.first(at);
  }

  // The documents with a split, if they are few and known.
  std::span<const int32_t> splitMask(const ClosenessLabel& label, int64_t candidateBudget) {
    auto at = std::ranges::find(labels, &label, [](const auto* offered) { return &offered->label; });
    assert(at != labels.end());
    const auto& a = *terms[(size_t)(at - labels.begin())].alternative;
    std::span<const int32_t> docs;
    if (a.completion && a.completion->split) {
      docs = expansions[a.completion->slot].forPositions(pool, weight, segment, demand);
    } else if (const DocSet* set = a.docs(segment.ord); set && set->type == DocSet::ARRAY) {
      docs = ((const ArrDocSet*)set)->docs();
    }
    return (int64_t)docs.size() <= candidateBudget ? docs : std::span<const int32_t>{};
  }

  double positionPostings(size_t field) const {
    double candidates = demand.expectedCandidates >= 0 ? demand.expectedCandidates : (double)demand.candidates;
    candidates = std::min(candidates, demand.scoredShare * segment.maxDoc());
    double windows = std::ceil((double)segment.maxDoc() / DocsEnumMeta::L1_DOCS);
    double covered = demand.expectedWindows >= 0 ? demand.expectedWindows : candidates;
    double fraction = std::min(covered, windows) / std::max(1.0, windows);
    double postings = 0;
    for (const auto& term : terms) {
      const auto& a = *term.alternative;
      if (a.field != (int32_t)field) continue;
      if (a.completion && !a.completion->segments.empty()) {
        // A prefix walk touches lists throughout its live windows, even
        // when only a few of their documents need a positional check.
        postings += fraction * (double)a.completion->segments[(size_t)segment.ord].terms.sum;
      } else {
        postings += std::min(candidates, (double)a.docFreq(segment)) * (a.phrase || a.completion ? 2 : 1);
      }
    }
    return postings;
  }

  // The score of a lone completion, and the bonus of a word longer than the
  // typed one. competitiveRange must skip no document that singleBonus reads.
  float alone(float text, float bonus) const { return fromExactText(text, 0.0f, lanes[0].factor, bonus); }
  float longerBonus(const Field& field, float u) const {
    return closeness::total(plan.weight, field.factor, times(field.shares.single.start, u));
  }

  int32_t competitiveRange(int32_t from, int32_t to, std::pmr::vector<int32_t>& docs) {
    const auto& a = *terms[0].alternative;
    const auto& field = fields[(size_t)a.field];
    const auto* norms = field.norms;
    if (!norms || !norms->isByDoc() || norms->isConstant()) return from;
    // The longer occurrences only help with start credit. A literal hit
    // may also ask for these positions, using its boosted text price.
    auto last = [&](bool exact) {
      int32_t n = 0;
      for (; n < 256; ++n) {
        float u = completionPrice(a.weight, *a.bm25.scorer, n);
        if (alone(a.textPrice(u, exact), longerBonus(field, u)) < batchFloor) break;
      }
      return n - 1;
    };
    auto longer = last(false);
    if (longer == 255) return from;
    auto exact = last(true);
    // The typed beginning need not be a word itself.
    auto* posting = a.wholeCount(segment.ord) > 0 ? a.info->docsState((size_t)segment.ord) : nullptr;
    std::optional<DocsOnlyEnum> literal;
    if (exact > longer && posting) literal.emplace(*posting);
    int32_t whole = literal ? literal->advance(from) : PostingsReader::END;
    auto* set = expansions[a.completion->slot].bitSet();
    NormMask known = set ? NormMask{{set->bits().words, (size_t)(segment.maxDoc() + 63LL) / 64}, 0,
                                   segment.maxDoc()} : NormMask{};
    auto covered = [&](int32_t end) { return (size_t)(end - from) >= 8 * docs.size() ? end : from; };
    docs.push_back(from);
    ReadRequestPoll poll;
    for (int32_t base = from + 1; base < to; base += std::min(64, to - base)) {
      poll();
      uint64_t hits = (set ? known.word(base) : ~0ull) & (~0ull >> (64 - std::min(64, to - base)));
      for (; hits; hits &= hits - 1) {
        int32_t doc = base + std::countr_zero(hits);
        auto norm = norms->byDocValue(doc);
        if (norm > longer) {
          if (norm > exact || !literal) continue;
          if (whole < doc) whole = literal->advance(doc);
          if (whole != doc) continue;
        }
        if (docs.size() == DocsEnumMeta::L1_DOCS) return covered(doc);
        docs.push_back(doc);
      }
    }
    return covered(to);
  }

  void openField(size_t f) {
    auto& field = fields[f];
    const auto& info = weight.getField((int32_t)f);
    const auto& record = *info.segInfos.at(segment.ord);
    const auto& planned = plan.fields[f];
    field.source = postingClosenessSource(pool, plan.reader, segment, record, planned.ends,
                                          planned.begun, planned.hasBegun, planned.frequent, demand.candidates,
                                          plan.wordRows, planned.hasBegun ? positionPostings(f) : 0, plan.memory,
                                          [this](const ClosenessLabel& label, int64_t budget) {
                                            auto pairs = splitMask(label, budget);
                                            auto docs = sparsePathMask(pairs.empty() ? budget : (int64_t)pairs.size());
                                            return docs.empty() ? pairs : docs;
                                          },
                                          !directPrefix() ? ClosenessRangeMask{} :
                                              ClosenessRangeMask([this](int32_t from, int32_t to, auto& docs) {
                                                return competitiveRange(from, to, docs);
                                              }));
    if (!parentCandidates.empty()) field.source->candidateBatch(parentCandidates);
    field.source->batch(batchDocs, batchFloor > 0.0f);
    if (record.norms()) {
#ifndef NDEBUG
      info.assertNormsReady((size_t)segment.ord);
#endif
      field.norms = pool.make<NormsReader>(segment.postingsReader(), record);
      field.lengths.emplace(*field.norms);
    }
  }

  float fromExactText(float text, float mixed, float factor, float bonus) const {
    // In exact arithmetic each mixed part is at least its factored price
    // in this reading, so factor * text cannot improve the mixed score.
    return paths.all() ? closeness::completeScore(text, factor, bonus) : closeness::mixedScore(mixed, factor, bonus);
  }

  // Four covers the widest 2.5x total with room for binary32 roundoff in
  // path sums, field mixing and the reading factor. Near underflow, or
  // with more adds than this margin covers, use the forward bound instead.
  float closedLimit(float text) const {
    if (paths.places() > 32768 || !(text >= std::numeric_limits<float>::min() * 65536.0f)) {
      return std::numeric_limits<float>::infinity();
    }
    return text * (4.0f * std::max(1.0f, plan.weight * std::max(1.0f, mostWhole[0])));
  }

  float fieldLimit(const Field& field, std::span<const ClosenessValue> values, bool frequent) const {
    float most = 0.0f;
    for (size_t start = 0, end; start < slotBounds.size(); start = end) {
      const auto& first = slotBounds[start].geometry;
      end = start + 1;
      if (first.run < 0) continue;
      while (end < slotBounds.size() && slotBounds[end].geometry.run == first.run) ++end;
      float anywhere = 0.0f, chain = 0.0f, total = 0.0f, literal = 0.0f;
      int64_t width = 1 + (int64_t)first.first;
      bool complete = true, allLiteral = true, wideLiteral = false;
      for (size_t i = start; i < end; ++i) {
        const auto& slot = slotBounds[i];
        complete &= slot.present();
        allLiteral &= slot.literal != NO_MATCH;
        wideLiteral |= slot.wideLiteral;
        total = roundedClauseScore(total + slot.price);
        if (!std::isfinite(total)) return std::numeric_limits<float>::infinity();
        if (slot.literal != NO_MATCH) literal = roundedClauseScore(literal + slot.literal);
        if (i == start) continue;
        const auto& before = slotBounds[i - 1];
        width += (int64_t)slot.geometry.first - before.geometry.last;
        if (before.present() && slot.present()) {
          float link = closeness::link(before.price, slot.price);
          chain = roundedClauseScore(chain + link);
          anywhere = std::max(anywhere, chain);
        } else chain = 0.0f;
      }
      most = std::max(most, anywhere);
      if (!complete) continue;
      const auto& shares = field.shares.forRun(end - start > 1);
      most = std::max(most, times(shares.start, total));
      if (shares.whole == shares.start || !allLiteral) continue;
      const auto& run = weight.getQuery().getLayout()->runs[(size_t)first.run];
      width += (int64_t)run.end - 1 - slotBounds[end - 1].geometry.last;
      // The single-token width does not describe a run that can use a split.
      if (wideLiteral || values.empty() || std::ranges::any_of(values, [&](auto value) {
            int64_t size = (int64_t)value.end - value.start;
            return size == width || (frequent && size == width + 1);
          })) {
        most = std::max(most, times(shares.whole, literal));
      }
    }
    return closeness::total(plan.weight, field.factor, most);
  }

  float positionalBonus(Field& field, const ProximityPlan::Field& planned,
                        std::span<const ClosenessSlot> ready, std::span<const ClosenessValue> values, size_t largest) {
    kernel.resize(2 * largest);
    leads.resize(values.size());
    auto lead = [&](int32_t start) { return field.source->frequentLead(start); };
    ClosenessField input{ready, weight.getQuery().getLayout()->runs, values, field.factor, field.shares, {}, plan.weight};
    if (planned.frequent && !planned.frequent->words.empty()) input.frequentLead.emplace(lead);
    return fieldCloseness(input, {kernel, leads});
  }

  float bonus(std::span<const int32_t> path, size_t lane, int32_t doc, size_t batchDoc,
              float text, float mixed, float floor, Probe& probe) {
    float best = 0.0f;
    for (size_t f = 0; f < fields.size(); ++f) {
      Field& field = fields[f];
      if (field.factor == 0.0f || (path.size() == 1 && field.shares.single.whole == 0.0f)) continue;
      const auto* record = weight.getField((int32_t)f).segInfos.at(segment.ord);
      const auto& planned = plan.fields[f];
      slotBounds.clear();
      priced.clear();
      singleKinds.clear();
      for (int32_t e : path) {
        auto geometry = plan.edges[(size_t)e].geometry[f];
        SlotBound slot{.geometry = geometry, .begin = priced.size(), .end = priced.size()};
        if (geometry.run >= 0) {
          for (size_t r = edges[(size_t)e].begin; r < edges[(size_t)e].end; ++r) {
            const auto& row = rows[r];
            if (row.field != (int32_t)f || !(row.lanes >> lane & 1)) continue;
            for (size_t t = row.begin; t < row.end; ++t) {
              if (!matches[t].docs.test(batchDoc)) continue;
              const auto& alternative = *terms[t].alternative;
              const auto* sim = CachedFieldInfo::normFree(*record) ? alternative.bm25.normFree : alternative.bm25.scorer;
              const auto& label = labels[t]->label;
              auto kind = label.matchedKind(planned.begun, matches[t].exact.test(batchDoc));
              if (!kind) continue;
              if (!field.source) openField(f);
              // A posting hit establishes that a sparse row has a norm.
              float price = completionPrice(alternative.weight, *sim, field.length(doc));
              slot.price = std::max(slot.price, price);
              // Pair membership does not say whether the second word is exact.
              bool begunSplit = label.shape == ClosenessLabel::Shape::BEGUN_SPLIT;
              if (*kind == ClosenessPlace::Kind::LITERAL || (begunSplit && label.literal)) {
                slot.literal = std::max(slot.literal, price);
                slot.wideLiteral |= begunSplit || label.shape == ClosenessLabel::Shape::SPLIT;
              }
              priced.push_back({&label, price});
              singleKinds.push_back(*kind);
            }
          }
        }
        slot.end = priced.size();
        slotBounds.push_back(slot);
      }
      if (priced.empty()) continue;
      bool frequent = planned.frequent && !planned.frequent->words.empty();
      auto keep = [&](float upper) {
        if (!std::isfinite(upper)) return true;
        if (upper <= best) return false;
        float bound = fromExactText(text, mixed, lanes[lane].factor, upper);
        if (bound >= floor) return true;
        probe.saved |= bound >= probe.coarse;
        return false;
      };
      if (!keep(fieldLimit(field, {}, frequent))) continue;
      field.source->row(doc);
      auto values = field.source->intervals();
      if (values.empty() || !keep(fieldLimit(field, values, frequent))) continue;
      if (path.size() == 1 && values.size() == 1 && values[0].start == 0 && values[0].end == 1) {
        probe.singleton = true;
        const auto& typed = slotBounds[0].geometry;
        if (typed.run < 0 || typed.first != 0) continue;
        const auto& run = weight.getQuery().getLayout()->runs[(size_t)typed.run];
        float price = 0.0f, literal = 0.0f;
        for (size_t i = 0; i < priced.size(); ++i) {
          auto shape = priced[i].label->shape;
          if (shape == ClosenessLabel::Shape::SPLIT || shape == ClosenessLabel::Shape::BEGUN_SPLIT) continue;
          price = std::max(price, priced[i].price);
          if (singleKinds[i] == ClosenessPlace::Kind::LITERAL) literal = std::max(literal, priced[i].price);
        }
        float forward = times(field.shares.single.start, price);
        if (typed.last == run.end - 1) {
          forward = std::max(forward, times(field.shares.single.whole, literal));
        }
        best = std::max(best, closeness::total(plan.weight, field.factor, forward));
        continue;
      }
      if (occurrences.size() < path.size()) {
        while (occurrences.size() < path.size()) occurrences.push_back(pool.make_vec<ClosenessPlace>());
      }
      slots.clear();
      size_t largest = 0;
      for (const auto& slot : slotBounds) {
        auto& out = *occurrences[slots.size()];
        out.clear();
        auto labels = std::span(priced).subspan(slot.begin, slot.end - slot.begin);
        if (!labels.empty() && values.size() == 1 && values.front().start == 0 && values.front().end == 1) {
          probe.singleton = true;
          for (const auto& offer : labels) {
            const auto& label = *offer.label;
            if (label.shape == ClosenessLabel::Shape::SPLIT || label.shape == ClosenessLabel::Shape::BEGUN_SPLIT) continue;
            // A label enters the singleton proof only on a posting hit.
            // Its exact bit is tracked separately from expansion membership.
            size_t t = (size_t)(slot.begin + (&offer - labels.data()));
            auto type = singleKinds[t];
            out.push_back({0, 0, offer.price, type});
          }
        } else if (!labels.empty()) {
          probe.readPositions = true;
          field.source->slot(labels, out);
        }
        largest = std::max(largest, out.size());
        slots.push_back({out, slot.geometry});
      }
      best = std::max(best, positionalBonus(field, planned, slots, values, largest));
    }
    return best;
  }

  std::optional<float> singleBonus(int32_t doc, size_t at, float text, float floor, Probe& probe) {
    size_t f = (size_t)terms[0].alternative->field;
    auto& field = fields[f];
    if (field.shares.single.whole == 0.0f) return 0.0f;
    const auto& typed = plan.edges[0].geometry[f];
    // With one eligible label, a longer word's text price is already u.
    // An exact hit needs the unboosted value as well.
    bool literal = matches[0].exact.test(at);
    if (!field.source) openField(f);
    float u = text;
    if (literal) {
      const auto& a = *terms[0].alternative;
      const auto& record = *weight.getField(a.field).segInfos.at(segment.ord);
      const auto* sim = CachedFieldInfo::normFree(record) ? a.bm25.normFree : a.bm25.scorer;
      u = completionPrice(a.weight, *sim, field.length(doc));
    }
    const auto& run = weight.getQuery().getLayout()->runs[(size_t)typed.run];
    const auto& shares = field.shares.single;
    const float longer = longerBonus(field, u);
    const float upper = literal ? closeness::total(plan.weight, field.factor, times(shares.whole, u)) : longer;
    if (probe.cuts(alone(text, upper), floor)) return 0.0f;
    field.source->row(doc);
    auto values = field.source->intervals();
    if (values.empty()) return 0.0f;
    if (values.size() == 1 && values[0].start == 0 && values[0].end == 1) {
      probe.singleton = true;
      if (typed.first != 0) return 0.0f;
      if (literal && typed.last == run.end - 1) return upper;
      return longer;
    }
    if (literal) {
      if (occurrences.empty()) occurrences.push_back(pool.make_vec<ClosenessPlace>());
      auto& out = *occurrences.front();
      PricedClosenessLabel offer{&exactLabel, u};
      field.source->slot(std::span(&offer, 1), out);
      probe.readPositions = true;
      ClosenessSlot slot{out, typed};
      float exact = positionalBonus(field, plan.fields[f], std::span(&slot, 1), values, out.size());
      // Longer occurrences can earn start alone, at the same tf-1 price.
      // If the literal supplies that much or the remaining bonus cannot
      // meet floor, there is no need to open the completion's position walk.
      if (exact >= longer || probe.cuts(alone(text, longer), floor)) return exact;
    }
    return {};
  }

  void finishPath(std::span<const int32_t> path, size_t lane, float text, int32_t doc, size_t at,
                  float& score, float floor, Probe& probe, Reading* reading) {
    float mixed = 0.0f;
    if (!paths.all()) {
      for (int32_t e : path) mixed = roundedClauseScore(mixed + parts[(size_t)e][at]);
    }
    float f = lanes[lane].factor;
    if (floor > 0.0f && closedLimit(text) != std::numeric_limits<float>::infinity()
        && probe.cuts(closedLimit(fromExactText(text, mixed, f, 0.0f)), floor)) return;
    probe.considered = true;
    auto single = directPrefix() ? singleBonus(doc, at, text, floor, probe) : std::optional<float>{};
    float b = single ? *single : bonus(path, lane, doc, at, text, mixed, floor, probe);
    float a = fromExactText(text, mixed, f, b);
    if (a > score && reading) *reading = lanes[lane].reading;
    score = std::max(score, a);
  }

  template<bool Witness>
  void priceText(const int32_t* docs, size_t size) {
    for (auto& hit : matches) hit = {};
    if constexpr (Witness) for (auto& row : rowWitness) std::fill_n(row.begin(), size, NONE);
    for (auto& part : parts) std::fill_n(part.begin(), size, NO_MATCH);
    Wanted all;
    all.set(docs, (int32_t)size);
    Capture<Witness> capture{*this, 0, nullptr, {}};
    for (size_t l = 0; l < lanes.size(); ++l) {
      capture.lane = l;
      for (size_t e = 0; e < edges.size(); ++e) {
        auto& text = edgePrices[l * edges.size() + e].text;
        if (scoreEdge(edges[e], l, &all, size, capture)) {
          std::copy_n(part.begin(), size, text.begin());
          if (!parts.empty()) raisePart(e, l, size);
        } else {
          std::fill_n(text.begin(), size, NO_MATCH);
        }
      }
    }
  }

  // A straight run in one field has a fixed text path. Its tf-1 sum is at
  // most its text sum. Actual E, independently of the length norm, bounds
  // how much of that run can fit and whether whole credit is possible.
  Shares* prepareShares(std::span<const int32_t> straight, size_t lane) {
    if (fields.size() != 1 || !plan.fields[0].ends || fields[0].factor == 0.0f) return nullptr;
    const auto& first = plan.edges[(size_t)straight.front()].geometry[0];
    const auto& last = plan.edges[(size_t)straight.back()].geometry[0];
    if (first.run < 0 || first.first < 0) return nullptr;
    int32_t before = -1;
    for (int32_t e : straight) {
      const auto& slot = plan.edges[(size_t)e].geometry[0];
      if (slot.run != first.run || slot.first <= before || slot.first != slot.last) return nullptr;
      before = slot.last;
      for (size_t r = edges[(size_t)e].begin; r < edges[(size_t)e].end; ++r) {
        if (!(rows[r].lanes >> lane & 1)) continue;
        for (size_t t = rows[r].begin; t < rows[r].end; ++t) {
          auto shape = labels[t]->label.shape;
          if (shape == ClosenessLabel::Shape::SPLIT || shape == ClosenessLabel::Shape::BEGUN_SPLIT) return nullptr;
        }
      }
    }
    auto runs = weight.getQuery().getLayout()->runs;
    const auto& field = fields[0];
    int32_t width = runs[(size_t)first.run].end;
    int64_t aligned = (int64_t)last.last + 1;
    int64_t span = aligned - first.first;
    bool lead = plan.fields[0].frequent && !plan.fields[0].frequent->words.empty();
    const auto& share = field.shares.forRun(straight.size() > 1);
    if (straight.size() > 32768) return nullptr;
    // Up to 32768 slots, the dyadic padding and its sum with one are exact.
    float H = straight.size() <= 2 ? closeness::link(share.exact, 0.0f)
        : 1.0f + 8.0f * (float)straight.size() * std::numeric_limits<float>::epsilon();
    auto* shares = pool.make<Shares>();
    const auto saturated = (int64_t)shares->any.size() - 1;
    auto fill = [&](int64_t from, int64_t to, float alignedShare) {
      from = std::min(from, saturated);
      to = std::min(to, saturated);
      const auto atLink = std::clamp(int64_t{2}, from, to);
      std::fill(shares->any.begin() + from, shares->any.begin() + atLink, alignedShare);
      std::fill(shares->any.begin() + atLink, shares->any.begin() + to, std::max(H, alignedShare));
    };
    fill(0, span, 0.0f);
    fill(span, aligned, share.exact);
    fill(aligned, saturated, share.start);
    shares->any.back() = std::max(H, share.start);
    shares->literal = shares->any;
    auto allowWhole = [&](int64_t code) {
      if ((uint64_t)code <= (uint64_t)saturated) {
        auto& limit = shares->literal[(size_t)code];
        limit = std::max(limit, share.whole);
      }
    };
    allowWhole(width);
    if (lead) allowWhole((int64_t)width + 1);
    allowWhole(saturated);
    return shares;
  }

  void prepareReadingPaths() {
    if (!paths.all() || paths.omissions != 0) return;
    readingPaths = pool.make_span<ReadingPath>(lanes.size());
    for (size_t l = 0; l < lanes.size(); ++l) {
      std::vector<int32_t> straight, joins;
      for (size_t e = 0; e < edges.size(); ++e) {
        const auto& edge = edges[e];
        auto offers = rows.subspan(edge.begin, edge.end - edge.begin);
        if (std::ranges::none_of(offers, [&](const Row& row) { return row.lanes >> l & 1; })) continue;
        (edge.places == 1 ? straight : joins).push_back((int32_t)e);
      }
      auto& path = readingPaths[l];
      path.joins = pool.copy_span(std::span(joins));
      if (straight.size() != paths.places()) continue;
      size_t place = 0;
      if (!std::ranges::all_of(straight, [&](int32_t e) { return (size_t)edges[(size_t)e].first == place++; })) continue;
      path.straight = pool.copy_span(std::span(straight));
      path.shares = prepareShares(path.straight, l);
      if (path.shares && batchEnds.empty()) batchEnds = pool.make_span<int32_t>(BATCH);
    }
  }

  template<bool DocFloors>
  bool boundBatch(size_t size, float floor, const float* floors, size_t& saved) {
    bool bounded = !batchEnds.empty() && (DocFloors || floor > 0.0f);
    beforeFacts = {};
    if (bounded) {
      if (!fields[0].source) openField(0);
      bounded = fields[0].source->singleEnds(batchEnds.first(size));
    }
    for (size_t lane = 0; lane < readingPaths.size(); ++lane) {
      auto& path = readingPaths[lane];
      if (path.straight.empty()) continue;
      auto prices = edgePrices.subspan(lane * edges.size(), edges.size());
      std::fill_n(path.text.begin(), size, 0.0f);
      for (int32_t e : path.straight) {
        const auto& text = prices[(size_t)e].text;
        for (size_t i = 0; i < size; ++i) path.text[i] += text[i];
      }
      path.joined = {};
      for (int32_t e : path.joins) {
        const auto& text = prices[(size_t)e].text;
        for (size_t i = 0; i < size; ++i) if (text[i] != NO_MATCH) path.joined.set(i);
      }
      if (!bounded || !path.shares) continue;
      const auto& shares = *path.shares;
      HitMask literal{{~0ull, ~0ull}};
      for (int32_t e : path.straight) {
        const auto& edge = edges[(size_t)e];
        HitMask here;
        for (size_t r = edge.begin; r < edge.end; ++r) {
          if (!(rows[r].lanes >> lane & 1)) continue;
          for (size_t t = rows[r].begin; t < rows[r].end; ++t) {
            if (labels[t]->label.literal) {
              here.words[0] |= matches[t].exact.words[0];
              here.words[1] |= matches[t].exact.words[1];
            }
          }
        }
        literal.words[0] &= here.words[0];
        literal.words[1] &= here.words[1];
        if ((literal.words[0] | literal.words[1]) == 0) break;
      }
      Floats coef;
      for (size_t i = 0; i < size; ++i) {
        int32_t end = batchEnds[i] < 0 ? 255 : std::min(255, batchEnds[i]);
        coef[i] = literal.test(i) ? shares.literal[(size_t)end] : shares.any[(size_t)end];
      }
      auto& texts = path.text;
      if (SkipStats::enabled) {
        for (size_t i = 0; i < size; ++i) if (texts[i] != NO_MATCH) beforeFacts.set(i);
      }
      auto cut = [&](auto minimum) {
        return TypedScoreBatch::cut(texts.data(), coef.data(), size, minimum, floor, plan.weight, fields[0].factor,
                                    lanes[lane].factor, path.joined);
      };
      if constexpr (DocFloors) saved = std::max(saved, cut(floors));
      else cut(floor);
    }
    return bounded;
  }

  bool directPrefix() const {
    return onePlace.size() == 1 && lanes.size() == 1 && onePlace[0].form == Form::PREFIX;
  }

  void prepareOnePlace() {
    onePlace = pool.make_span<OnePlaceTerm>(terms.size());
    std::array<float, std::size(READINGS)> texts{};
    std::array<float, std::size(READINGS)> bonuses{};
    for (const Row& row : rows) {
      size_t f = (size_t)row.field;
      const auto& field = fields[f];
      const auto& planned = plan.fields[f];
      const auto& record = *weight.getField(row.field).segInfos.at(segment.ord);
      const auto& typed = plan.edges[0].geometry[f];
      const auto& shares = field.shares.single;
      for (size_t t = row.begin; t < row.end; ++t) {
        const auto& a = *terms[t].alternative;
        const auto& label = labels[t]->label;
        const auto* sim = CachedFieldInfo::normFree(record) ? a.bm25.normFree : a.bm25.scorer;
        float bonus = 0.0f;
        if (typed.run >= 0 && shares.whole > 0.0f) {
          bonus = closeness::total(plan.weight, field.factor, times(shares.whole, completionPrice(a.weight, *sim, 0)));
        }
        auto& term = onePlace[t];
        term = {.text = terms[t].highest(segment, weight, row.minNorm), .bonus = bonus,
                .lanes = row.lanes, .minNorm = row.minNorm, .form = Form::PLAIN};
        if (typed.run >= 0 && label.literal) {
          if (label.shape == ClosenessLabel::Shape::PREFIX) {
            term.form = Form::PREFIX;
            if (a.wholeCount(segment.ord) > 0) term.spelling = a.info->docsState((size_t)segment.ord);
          } else if (label.shape == ClosenessLabel::Shape::TERM && bonus > 0.0f) {
            term.form = Form::TERM;
          }
        }
        if ((term.form == Form::TERM || term.spelling) && shares.whole > shares.start && planned.ends
            && !record.endValueRanks() && record.docsWithField == segment.maxDoc()) {
          // Stored end positions account for stacks and holes.
          const auto& run = weight.getQuery().getLayout()->runs[(size_t)typed.run];
          term.wholeEnd = (int64_t)run.end + typed.first - typed.last;
          term.lead = planned.frequent && !planned.frequent->words.empty();
        }
        placeMasks += (a.completion || term.form == Form::TERM) + (term.spelling != nullptr) + (term.wholeEnd > 0);
        for (uint32_t lanes = term.lanes; lanes != 0; lanes &= lanes - 1) {
          size_t l = (size_t)std::countr_zero(lanes);
          bonuses[l] = std::max(bonuses[l], bonus);
          texts[l] = std::max(texts[l], term.text);
        }
      }
    }
    for (size_t t = 0; t < onePlace.size(); ++t) {
      auto& term = onePlace[t];
      for (uint32_t available = term.lanes; available != 0; available &= available - 1) {
        size_t l = (size_t)std::countr_zero(available);
        float asText = closeness::completeScore(term.text, lanes[l].factor, bonuses[l]);
        float asBonus = term.bonus > 0.0f ? closeness::completeScore(texts[l], lanes[l].factor, term.bonus) : NO_MATCH;
        term.highest = std::max({term.highest, asText, asBonus});
      }
    }
    if (directPrefix()) {
      exactLabel = labels[0]->label;
      exactLabel.shape = ClosenessLabel::Shape::TERM;
    }
  }

  void priceOnePlace(const Windows& windows, Outline::Distance distance, uint32_t wanted,
                     int64_t mostBlocks, const GatheredMatches* gathered, float floor) {
    size_t size = windows.count();
    for (size_t t = 0; t < onePlace.size(); ++t) {
      auto& prices = placeLook->prices[t];
      auto& term = onePlace[t];
      std::fill_n(prices.text.begin(), size, NO_MATCH);
      if (term.form == Form::PREFIX) std::fill_n(prices.unit.begin(), size, NO_MATCH);
      // A term can reach the floor as a source of either text or bonus.
      if (!(wanted & term.lanes) || term.highest < floor) continue;
      const auto& a = *terms[t].alternative;
      Matches::Bits selected;
      NormMask candidates{}, exact{};
      if (gathered) {
        const auto* bits = gathered->matches.termBits(t);
        if (!bits) continue;
        if (a.completion || term.form == Form::TERM) {
          for (size_t w = 0; w < gathered->bits.size(); ++w) selected[w] = (*bits)[w] & gathered->bits[w];
          candidates = gathered->mask(selected);
        }
        if (term.spelling) {
          if (!term.literal) {
            term.literal = pool.make<DocsOnlyEnum>(*term.spelling);
            term.literalDocs = pool.make<Matches::Bits>();
          }
          auto words = std::span(*term.literalDocs).first(gathered->bits.size());
          std::ranges::fill(words, 0);
          term.literal->intoBitSet(words, gathered->start, gathered->end);
          exact = gathered->mask(words);
        }
      }
      const auto* mask = candidates.bits.empty() ? nullptr : &candidates;
      if (term.form == Form::PLAIN) {
        outlines[t].raise(a, pool, weight, segment, windows, distance, mostBlocks,
                          prices.text.data(), expansions, mask, term.minNorm);
      } else {
        const auto* expansion = a.completion ? &expansions[a.completion->slot] : nullptr;
        outlines[t].raiseTextAndUnit(a, pool, weight, segment, windows, distance, mostBlocks, expansion,
            mask, exact.bits.empty() ? nullptr : &exact, term.minNorm, prices.unit.data(), prices.text.data());
      }
    }
  }

  float offersForPart(int32_t from, size_t part, uint32_t wanted, const GatheredMatches* gathered,
                      std::span<PlaceOffer>& texts, std::span<PlaceOffer>& bonuses) const {
    size_t textSize = 0, bonusSize = 0;
    float mostText = NO_MATCH;
    uint64_t candidates = gathered ? gathered->mask().word(from) : ~0ull;
    if (!candidates) {
      texts = {};
      bonuses = {};
      return mostText;
    }
    for (size_t t = 0; t < onePlace.size(); ++t) {
      const auto& p = placeLook->prices[t];
      const auto& term = onePlace[t];
      float text = p.text[part];
      if (text == NO_MATCH && (term.form != Form::PREFIX || p.unit[part] == NO_MATCH)) continue;
      uint64_t docs = ~0ull;
      if (gathered) {
        const auto* bits = gathered->matches.termBits(t);
        assert(bits);
        docs = candidates & gathered->mask(*bits).word(from);
        if (!docs) continue;
      }
      uint8_t use = (uint8_t)(wanted & term.lanes);
      auto add = [&](float price, float bonus, uint64_t hits) {
        mostText = std::max(mostText, price);
        texts[textSize++] = {hits, price, use};
        if (bonus > 0.0f) bonuses[bonusSize++] = {hits, bonus, use};
      };
      const auto& a = *terms[t].alternative;
      const auto& field = fields[(size_t)a.field];
      auto wholeBonus = [&](float unit) {
        return closeness::total(plan.weight, field.factor, times(field.shares.single.whole, unit));
      };
      if (term.form == Form::PLAIN) {
        add(text, std::min(term.bonus, wholeBonus(text)), docs);
        continue;
      }
      float unit = p.unit[part];
      if (term.form == Form::PREFIX) {
        uint64_t exact = gathered && term.literalDocs ? gathered->mask(*term.literalDocs).word(from) : 0;
        uint64_t begun = docs & ~exact;
        if (begun && unit != NO_MATCH) add(unit, longerBonus(field, unit), begun);
        if (gathered) docs &= exact;
      }
      // The matching term's text impact also bounds its tf-1 price.
      unit = std::min(unit, text);
      if (term.form == Form::PREFIX) text = a.textPrice(unit, true);
      if (!docs || unit == NO_MATCH || text == NO_MATCH) continue;
      float start = longerBonus(field, unit);
      add(text, start, docs);
      float whole = wholeBonus(unit);
      if (whole > start) bonuses[bonusSize++] = {docs, whole, use, term.wholeEnd > 0 ? (int32_t)t : -1};
    }
    texts = texts.first(textSize);
    bonuses = bonuses.first(bonusSize);
    return mostText;
  }

  void boundWholeOffers(std::span<PlaceOffer> bonuses, float mostText, float floor,
                        int32_t from, int32_t past, bool gathered) {
    for (auto& offer : bonuses) {
      if (offer.endTerm < 0) continue;
      float factor = lanes[(size_t)std::countr_zero(offer.lanes)].factor;
      if (closeness::completeScore(mostText, factor, offer.price) < floor) continue;
      size_t t = (size_t)offer.endTerm;
      const auto& term = onePlace[t];
      int32_t f = terms[t].alternative->field;
      auto& field = fields[(size_t)f];
      if (!field.ends) {
        const auto& record = *weight.getField(f).segInfos.at(segment.ord);
        field.ends = pool.make_scoped<ValueIntervals<>>(segment, record, true, -1, demand.candidates);
      }
      auto hi = term.wholeEnd + term.lead;
      if (gathered) {
        offer.docs = field.ends->keepSingleEnds(from, offer.docs, term.wholeEnd, hi);
      } else if (!field.ends->mayHaveSingleEnd(from, past, term.wholeEnd, hi)) {
        offer.docs = 0;
      }
    }
  }

  // Increasing text prices need decreasing bonuses. Walk the bonus offers
  // once per reading and intersect each text mask with the accumulated donors.
  uint64_t competitiveOffers(std::span<PlaceOffer> texts, std::span<PlaceOffer> bonuses,
                            uint32_t wanted, float floor) const {
    if (texts.empty()) return 0;
    if (!bonuses.empty()) {
      std::ranges::sort(texts, {}, &PlaceOffer::price);
      std::ranges::sort(bonuses, std::greater{}, &PlaceOffer::price);
    }
    uint64_t kept = 0;
    for (; wanted != 0; wanted &= wanted - 1) {
      size_t l = (size_t)std::countr_zero(wanted);
      uint32_t bit = 1u << l;
      float factor = lanes[l].factor;
      size_t from = 0;
      uint64_t donors = 0;
      for (const auto& text : texts) {
        if (!(text.lanes & bit)) continue;
        if (closeness::completeScore(text.price, factor, 0.0f) >= floor) {
          kept |= text.docs;
          continue;
        }
        for (; from < bonuses.size(); ++from) {
          const auto& bonus = bonuses[from];
          if (closeness::completeScore(text.price, factor, bonus.price) < floor) break;
          if (bonus.lanes & bit) donors |= bonus.docs;
        }
        kept |= text.docs & donors;
      }
    }
    return kept;
  }

  void lookOnePlace(const Windows& windows, Outline::Distance distance, uint32_t wanted, int64_t mostBlocks,
                    std::span<Floats> limits, GatheredMatches* gathered, float floor) {
    if (!placeLook) {
      placeLook = pool.make<PlaceLook>(PlaceLook{pool.make_span<PlacePrices>(onePlace.size()),
          pool.make_span<PlaceOffer>(2 * onePlace.size()), pool.make_span<PlaceOffer>(3 * onePlace.size())});
    }
    assert(!gathered || windows.shift == 6);
    priceOnePlace(windows, distance, wanted, mostBlocks, gathered, floor);
    float discarded = NO_MATCH;
    for (const auto& term : onePlace) {
      if (term.highest < floor) discarded = std::max(discarded, term.highest);
    }
    int64_t cuts = 0;
    for (size_t i = 0; i < windows.count(); ++i) {
      int32_t from = windows.base + ((int32_t)i << windows.shift);
      int32_t past = (int32_t)std::min<int64_t>(windows.end, (int64_t)from + (1 << windows.shift));
      auto texts = placeLook->texts;
      auto bonuses = placeLook->bonuses;
      float mostText = offersForPart(from, i, wanted, gathered, texts, bonuses);
      boundWholeOffers(bonuses, mostText, floor, from, past, gathered != nullptr);
      bool competitive = false;
      for (size_t l = 0; l < limits.size(); ++l) {
        float text = NO_MATCH, bonus = 0.0f;
        for (const auto& offer : texts) {
          if (offer.lanes >> l & 1) text = std::max(text, offer.price);
        }
        for (const auto& offer : bonuses) {
          if (offer.docs && (offer.lanes >> l & 1)) bonus = std::max(bonus, offer.price);
        }
        limits[l][i] = text == NO_MATCH ? discarded : std::max(discarded, closeness::completeScore(text, lanes[l].factor, bonus));
        competitive |= limits[l][i] >= floor;
      }
      if (gathered && competitive) cuts += gathered->keep(from, competitiveOffers(texts, bonuses, wanted, floor));
    }
    if (cuts && SkipStats::enabled) SkipStats::proximityEssentialCuts += cuts;
  }

public:
  ProximityPrices(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Query::Demand demand,
                  Query::SupplierExecutionMode mode, CompletionStates expansions)
      : Prices(pool, weight, segment, demand, mode, expansions, true), plan(*weight.getProximity()),
        labels(pool.make_span<const ProximityPlan::Alternative*>(terms.size())),
        matches(pool.make_span<Hits>(terms.size())), rowWitness(pool.make_span<Ids>(rows.size())),
        edgePrices(pool.make_span<EdgePrices>(edges.size() * lanes.size())),
        fields(pool.make_span<Field>(plan.fields.size())), prefixes(pool.make_span<Prefix>(paths.places() + 1)),
        boundStates(pool.make_span<Bound>(paths.rows)), boundValues(pool.make_span<Floats>(edges.size())),
        chosen(*pool.make_vec<int32_t>()), challenger(*pool.make_vec<int32_t>()), incumbent(*pool.make_vec<int32_t>()),
        slots(*pool.make_vec<ClosenessSlot>()), occurrences(*pool.make_vec<ClosenessSource::Places*>()),
        priced(*pool.make_vec<PricedClosenessLabel>()), slotBounds(*pool.make_vec<SlotBound>()),
        singleKinds(*pool.make_vec<ClosenessPlace::Kind>()), kernel(*pool.make_vec<ClosenessState>()),
        leads(*pool.make_vec<float>()), candidateScores(*pool.make_vec<float>()) {
    std::vector<uint8_t> present(fields.size());
    for (size_t e = 0; e < edges.size(); ++e) {
      const auto& edge = edges[e];
      const auto& from = weight.getEdges()[e];
      for (size_t r = edge.begin; r < edge.end; ++r) {
        present[(size_t)rows[r].field] = true;
        for (size_t t = rows[r].begin; t < rows[r].end; ++t) {
          labels[t] = &plan.edges[e].alternatives[(size_t)(terms[t].alternative - from.alternatives.data())];
        }
      }
    }
    std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> originalPaths;
    for (size_t f = 0; f < fields.size(); ++f) {
      const auto& planned = plan.fields[f];
      if (!present[f] || planned.factor == 0.0f) continue;
      const auto& info = weight.getField((int32_t)f);
      const auto* record = info.segInfos.at(segment.ord);
      if (!record || (planned.ends && !record->valueEnds())) continue;
      auto& field = fields[f];
      field.factor = planned.factor;
      field.shares = planned.shares;
      mostFieldFactor = std::max(mostFieldFactor, field.factor);
      for (bool many : {false, true}) mostWhole[many] = std::max(mostWhole[many], field.shares.forRun(many).whole);
      // The original analysis has one segmentation for this field. Do not
      // admit a path with a hole in its coverage of the query places.
      std::vector<int32_t> original;
      int32_t next = 0;
      for (size_t e = 0; e < edges.size(); ++e) {
        if (edges[e].first != next || plan.edges[e].geometry[f].origin != TypedLayout::Origin::ORIGINAL) continue;
        original.push_back((int32_t)e);
        next += edges[e].places;
      }
      if ((size_t)next == paths.places()) {
        auto same = std::ranges::find_if(originalPaths, [&](const auto& p) { return p.first == original; });
        if (same == originalPaths.end()) originalPaths.emplace_back(std::move(original), std::vector{(int32_t)f});
        else same->second.push_back((int32_t)f);
      }
    }
    auto kept = pool.make_span<Original>(originalPaths.size());
    for (size_t i = 0; i < kept.size(); ++i) {
      auto& [path, literalFields] = originalPaths[i];
      kept[i] = {pool.copy_span(std::span(path)), pool.copy_span(std::span(literalFields))};
    }
    originals = kept;
    fixedPath = paths.all() && paths.omissions == 0 && edges.size() == paths.places()
        && std::ranges::all_of(edges, [](const Edge& edge) { return edge.places == 1; });
    prepareReadingPaths();
    if (fields.size() == 1 && (paths.places() > 1 || !expansions.empty())) {
      auto literal = pool.make_span<uint8_t>(terms.size());
      std::ranges::transform(labels, literal.begin(), [](const auto* label) { return (uint8_t)label->label.literal; });
      enableJoint(literal);
      if (hasJoint()) boundLiterals = pool.make_span<Floats>(edges.size());
      int32_t run = plan.edges.empty() ? -1 : plan.edges.front().geometry[0].run;
      oneRun = run >= 0 && std::ranges::all_of(plan.edges, [&](const ProximityPlan::Edge& edge) {
        return edge.geometry[0].run == run;
      });
    }
    if (fixedPath && paths.places() == 1 && tie == 0.0f && (mostWhole[0] > 0.0f || !expansions.empty())) {
      prepareOnePlace();
    }

    // The base constructor left each row's segment-wide text ceiling set.
    boundAll();
  }

  void settle() {
    if (!onePlace.empty()) return;
    imagine();
    boundAll();
  }

  bool groupTerms() const { return !onePlace.empty(); }

  size_t closeMasks() const { return onePlace.empty() ? Prices::closeMasks() : placeMasks; }

  void look(const Windows& windows, Outline::Distance distance, uint32_t wanted, int64_t mostBlocks,
            std::span<Floats> limits, GatheredMatches* gathered = nullptr, float floor = 0.0f) {
    pollReadRequest();
    if (!onePlace.empty()) {
      lookOnePlace(windows, distance, wanted, mostBlocks, limits, gathered, floor);
    } else {
      auto candidates = gathered ? gathered->mask() : NormMask{};
      raiseRows(windows, distance, wanted, mostBlocks, gathered ? &candidates : nullptr);
      boundRows(wanted, limits, windows.count());
    }
    jointLook(windows, distance, limits, floor, [&](auto byLane, auto codes) {
      boundRows((1u << this->limits()) - 1, byLane, codes.size(), codes);
    });
  }

  // The segment's joint length ceiling applies before opening text or
  // positional cursors. The candidate batch then carries only viable rows.
  int32_t keepCandidateFloors(int32_t* docs, float* scores, std::span<const float> floors,
                              std::span<float> keptFloors) {
    if (!joint) prepareJoint();
    const auto& j = *joint;
    if (!j.norms.isByDoc()) {
      std::ranges::copy(floors, keptFloors.begin());
      return (int32_t)floors.size();
    }
    const auto& upper = jointRegion(true, 0, j.codes, NO_MATCH, [&](auto byLane, auto codes) {
      boundRows((1u << limits()) - 1, byLane, codes.size(), codes);
    }).byNorm;
    int32_t count = (int32_t)floors.size();
    int32_t write = 0;
    for (int32_t start = 0; start < count; start += BATCH) {
      uint8_t norms[BATCH];
      int32_t size = std::min<int32_t>(BATCH, count - start);
      j.norms.byDocValues(docs + start, size, norms);
      for (int32_t i = 0; i < size; ++i) {
        int32_t at = start + i;
        float floor = floors[(size_t)at];
        if (upper[norms[i]] < floor) continue;
        docs[write] = docs[at];
        scores[write] = scores[at];
        keptFloors[(size_t)write++] = floor;
      }
    }
    return write;
  }

  void candidateBatch(std::span<const int32_t> docs) {
    parentCandidates = docs;
    for (Field& field : fields) if (field.source) field.source->candidateBatch(docs);
  }

  std::span<float> candidatePriceBuffer(size_t size) {
    candidateScores.resize(size);
    return candidateScores;
  }

  template<bool DocFloors = false>
  size_t score(const int32_t* docs, int32_t n, float* scores, const Limits& limits, float floor,
               uint8_t* omitted = nullptr, bool known = false, Reading* readings = nullptr,
               const float* floors = nullptr) {
    assert(n > 0 && n <= BATCH);
    if (paths.omissions > 0 && tie == 0.0f && known && omitted
        && std::ranges::all_of(std::span(omitted, (size_t)n), [](uint8_t lacks) { return lacks > 0; })) {
      Prices::score(docs, n, scores, limits, NO_MATCH, omitted, known, readings);
      return 0;
    }
    if (SkipStats::enabled) SkipStats::typoDocsScored += n;
    pollReadRequest();
    size_t size = (size_t)n;
    batchDocs = {docs, size};
    batchFloor = floor;
    for (Field& field : fields) {
      if (field.source) field.source->batch(batchDocs, batchFloor > 0.0f);
    }
    if (fixedPath) priceText<false>(docs, size);
    else priceText<true>(docs, size);
    size_t savedByBatch = 0;
    bool tableBound = !readingPaths.empty() && boundBatch<DocFloors>(size, floor, floors, savedByBatch);
    size_t savedByPath = 0;
    std::span<const Floats> missing;
    if (!paths.all()) scoreEnough(scores, size);
    else {
      std::fill_n(scores, size, NO_MATCH);
      if (paths.omissions > 0) missing = follow(states, size, [this](const Edge& edge) { return bestPart(edge); });
    }
    for (size_t i = 0; i < size; ++i) {
      float minimum = DocFloors ? floors[i] : floor;
      if constexpr (DocFloors) {
        if (minimum == std::numeric_limits<float>::infinity()) {
          scores[i] = NO_MATCH;
          ++savedByPath;
          continue;
        }
      }
      if (paths.omissions > 0 && known && omitted && omitted[i] > 0) {
        scores[i] = times(omissionFactors[omitted[i]], missing[omitted[i]][i]);
        continue;
      }
      Probe probe;
      if constexpr (DocFloors) probe.coarse = floor;
      bool completePath = false;
      for (size_t l = 0; l < lanes.size(); ++l) {
        auto prices = std::span(edgePrices).subspan(l * edges.size(), edges.size());
        const ReadingPath* straight = readingPaths.empty() ? nullptr : &readingPaths[l];
        if (straight && straight->straight.empty() && straight->joins.empty()) continue;
        bool replay = !straight || straight->straight.empty() || straight->joined.test(i);
        float text = replay ? choose(prices, i) : straight->text[i];
        if (text == NO_MATCH) continue;
        completePath = true;
        auto path = replay ? std::span<const int32_t>(chosen) : straight->straight;
        finishPath(path, l, text, docs[i], i, scores[i], minimum, probe, readings ? &readings[i] : nullptr);
        if (!replay || lanes[l].reading != Reading::TYPED) continue;
        for (const auto& original : originals) {
          if (std::ranges::equal(original.path, chosen)) continue;
          bool literal = std::ranges::any_of(original.fields, [&](int32_t field) {
            return std::ranges::all_of(original.path, [&](int32_t e) { return hasOriginal((size_t)e, field, l, i); });
          });
          if (!literal) continue;
          float literalText = 0.0f;
          for (int32_t e : original.path) literalText = roundedClauseScore(literalText + prices[(size_t)e].text[i]);
          finishPath(original.path, l, literalText, docs[i], i, scores[i], minimum, probe, readings ? &readings[i] : nullptr);
        }
      }
      if (SkipStats::enabled && tableBound && !completePath && beforeFacts.test(i)) ++SkipStats::proximityFactCuts;
      if constexpr (DocFloors) savedByPath += probe.saved;
      if (SkipStats::enabled && completePath) {
        if (probe.readPositions) ++SkipStats::proximityPositionDocs;
        else if (probe.singleton) ++SkipStats::proximitySingletonProofs;
        else if (probe.considered) ++SkipStats::proximityFactCuts;
        else ++SkipStats::proximityTextCuts;
      }
      if (paths.all() && !completePath && scores[i] == NO_MATCH && !missing.empty()) {
        size_t lacks = 1;
        while (lacks < paths.omissions && missing[lacks][i] == NO_MATCH) ++lacks;
        scores[i] = times(omissionFactors[lacks], missing[lacks][i]);
        if (omitted) omitted[i] = (uint8_t)lacks;
      } else if (omitted) {
        omitted[i] = 0;
      }
    }
    return std::max(savedByBatch, savedByPath);
  }
};
