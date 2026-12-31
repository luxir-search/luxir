// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Shares the text readers and their row/edge maxima. Positional state lives
// only in this policy; none is placed in the ordinary scorer or price rows.
class ProximityPrices : public Prices {
  friend class TextCeilings;
  static constexpr int32_t NONE = -1;
  static constexpr int32_t OMITTED = -2;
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
  using Pass = ClosenessSlot::Pass;
  struct SlotShape {
    TypedLayout::Word geometry;
    Pass pass;
  };
  struct PathGeometry {
    std::span<const TypedLayout::Run> runs;
    std::span<const SlotShape> slots = {};  // by group and path slot, empty for a full path
  };
  struct BonusLimit {
    float text;
    float reading;
    float omission = 1.0f;
    bool mixed = false;

    float score(float upper) const {
      if (!mixed) return closeness::completeScore(text, reading, upper);
      float sum = closeness::mixedScore(text, reading, upper);
      return omission == 1.0f ? sum : times(omission, sum);
    }
  };
  struct SlotBound {
    TypedLayout::Word geometry;
    size_t begin;
    size_t end;
    Pass pass;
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

    void record(bool matched, bool cutByFacts = false) const {
      if (readPositions) ++SkipStats::proximityPositionDocs;
      else if (singleton) ++SkipStats::proximitySingletonProofs;
      else if (considered || cutByFacts) ++SkipStats::proximityFactCuts;
      else if (matched) ++SkipStats::proximityTextCuts;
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
    size_t group = 0;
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
  size_t positionalOmissions = 0;
  bool shortLast = false;
  double mostLackingShare = 0.0;
  float mostReadingFactor = 0.0f;
  std::span<int32_t> groupFields;  // one scoring field per analysis group
  std::span<int32_t> originalWords;  // word ordinal by analysis group and starting place
  std::span<TypedLayout::Run> shortenedRuns;
  std::span<SlotShape> shortenedSlots;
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
  std::vector<float, MemPool::allocator<float>>& candidateScores;
  std::span<ReadingPath> readingPaths;
  std::span<int32_t> batchEnds;
  std::span<Pass> passes;  // by edge and field, empty if closeness never leaves out a word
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

  template<bool Lacking = false>
  float positionalLimit(std::span<const EdgePrices> text, size_t at, bool coupled, bool oneToken,
                        size_t omissions = 0, std::span<Floats> lacking = {}, float factor = 1.0f) {
    if (oneToken && oneRun) {
      // Stacks still use multiple tokens. A shared term in two slots can
      // stand at only one position, so it earns neither a link nor an
      // aligned run. A join covering the whole run is one slot.
      float standalone = 0.0f;
      float literal = 0.0f;
      const auto& shares = fields[0].shares.single;
      for (size_t e = 0; e < edges.size(); ++e) {
        if (text[e].text[at] == NO_MATCH) continue;
        size_t k = paths.places() - (size_t)edges[e].places;
        if (k == 0) {
          standalone = std::max(standalone, boundValues[e][at]);
          literal = std::max(literal, boundLiterals[e][at]);
        } else if constexpr (Lacking) {
          if (k <= omissions && !(shortLast && paths.places() - k == 2
                                  && (size_t)(edges[e].first + edges[e].places) == paths.places())) {
            float upper = std::max(times(shares.start, boundValues[e][at]), times(shares.whole, boundLiterals[e][at]));
            lacking[k][at] = std::max(lacking[k][at], times(factor, closeness::total(plan.weight, mostFieldFactor, upper)));
          }
        }
      }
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
      bool optional = false;
      void begin(Bound& cell, bool root) {
        cell = {root ? 0.0f : NO_MATCH, 0.0f, 0.0f, root ? 0.0f : NO_MATCH};
      }
      void join(Bound& to, const Bound& from) { to = from; }
      bool open(const Edge& edge) {
        size_t e = (size_t)(&edge - scorer.edges.data());
        value = scorer.boundValues[e][at];
        if (literals) literal = scorer.boundLiterals[e][at];
        rootEdge = edge.first == 0;
        optional = scorer.mayPass(e);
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
        if (optional) to.literal = std::max(to.literal, from.literal);
      }
    };
    PathStates states(paths.places(), Lacking ? omissions : 0, true);
    const auto last = followPaths(paths, states, boundStates, std::span<const Edge>(edges),
                                  Ops{*this, text, at, coupled && oneRun});
    auto upper = [&](const Bound& bound, bool many) {
      if (bound.sum == NO_MATCH) return 0.0f;
      if (!std::isfinite(bound.sum) || !std::isfinite(bound.links)) return std::numeric_limits<float>::infinity();
      float aligned;
      if (coupled && oneRun) {
        const auto& shares = fields[0].shares.forRun(many);
        aligned = times(shares.start, bound.sum);
        if (bound.literal != NO_MATCH) aligned = std::max(aligned, times(shares.whole, bound.literal));
      } else {
        aligned = times(mostWhole[many], bound.sum);
      }
      return closeness::total(plan.weight, mostFieldFactor, std::max(many ? withLeftOut(bound.links) : 0.0f, aligned));
    };
    if constexpr (Lacking) {
      for (size_t k = 1; k <= omissions; ++k) {
        const Bound* bound = &last[k];
        if (shortLast && paths.places() - k == 2) {
          // Two places suffice only if the final one-letter beginning was left out.
          size_t before = paths.places() - 1;
          assert(paths.mayMiss(before));
          bound = &boundStates[before % paths.rows * states.count + k - 1];
        }
        lacking[k][at] = std::max(lacking[k][at], times(factor, upper(*bound, true)));
      }
    }
    return upper(last[0], paths.places() > 1);
  }

  void boundRows(uint32_t wanted, std::span<Floats> limits, size_t n, std::span<const uint8_t> codes = {},
                 size_t first = 0) {
    for (auto& limit : limits) std::fill_n(limit.begin(), n, NO_MATCH);
    for (auto& best : parts) std::fill_n(best.begin(), n, NO_MATCH);
    bool all = paths.all();
    bool mixed = (wanted >> wholes()) != 0;
    size_t positional = mixed ? positionalOmissions : 0;
    std::array<Floats, 1 + TypoQuery::MAX_OMISSIONS> lacking;
    for (size_t k = 1; k <= positional; ++k) std::fill_n(lacking[k].begin(), n, 0.0f);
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
        if (edges[e].rank >= first && scoreEdge(edges[e], l, nullptr, n, capture)) {
          std::copy_n(part.begin(), n, text[e].text.begin());
          if (mixed) raisePart(e, l, n);
        } else {
          std::fill_n(text[e].text.begin(), n, NO_MATCH);
        }
      }
      if (!complete && all && positional == 0) continue;
      if (complete) {
        scoreComplete(limits[l].data(), n, [&](const Edge& edge) {
          return &text[(size_t)(&edge - edges.data())].text;
        });
      }
      for (size_t i = 0; i < n; ++i) {
        if (all && limits[l][i] == NO_MATCH && positional == 0) continue;
        bool oneToken = !codes.empty() && codes[i] == 1;
        float bonus = positional ? positionalLimit<true>(text, i, !codes.empty(), oneToken, positional, lacking, lanes[l].factor)
                                 : positionalLimit(text, i, !codes.empty(), oneToken);
        if (all && limits[l][i] != NO_MATCH) {
          limits[l][i] = closeness::completeScore(limits[l][i], lanes[l].factor, bonus);
        } else if (!all) {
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
    limitLacking(limits, n, positional ? std::span<const Floats>(lacking).first(positional + 1)
                                      : std::span<const Floats>{});
  }

  // In the segment, from what the rows have there.
  void boundAll() {
    std::array<Floats, std::tuple_size_v<Limits>> all;
    boundRows((1u << limits()) - 1, std::span(all).first(limits()), 1);
    setHighest(std::span(all).first(limits()));
    if (positionalOmissions == 0) return;
    // Without the cheapest leads, bound both the text and the bonus on the
    // edges that can still be present. A join can itself be one of the leads.
    for (size_t first = 1; first <= positionalOmissions; ++first) {
      boundRows(((1u << paths.omissions) - 1) << wholes(), std::span(all).first(limits()), 1, {}, first);
      float most = NO_MATCH;
      for (size_t k = first; k <= paths.omissions; ++k) most = std::max(most, all[wholes() + k - 1][0]);
      highest[wholes() + paths.omissions + first - 1] = most;
    }
  }

  void walk(int32_t end, auto& into, size_t stride = 1, size_t lacks = 0) const {
    while (end > 0) {
      int32_t edge = prefixes[(size_t)end * stride + lacks].edge;
      if (edge == OMITTED) {
        --end;
        --lacks;
        continue;
      }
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

  void chooseLacking(size_t doc, size_t lacks) {
    // An omission is visited first at a boundary, then edges in their order.
    // Keep the first predecessor at the best mixed text score, preferring
    // the original spelling when two edges cover the same places.
    struct Ops {
      ProximityPrices& owner;
      size_t doc;
      int32_t edge = NONE;
      float price = NO_MATCH;

      void begin(Prefix& to, bool root) { to = {root ? 0.0f : NO_MATCH, 0, 0, NONE}; }
      void join(Prefix& to, const Prefix& from) {
        if (from.text > to.text) to = {from.text, 0, 0, OMITTED};
      }
      bool open(const Edge& pathEdge) {
        edge = (int32_t)(&pathEdge - owner.edges.data());
        price = owner.parts[(size_t)edge][doc];
        return price != NO_MATCH;
      }
      void take(Prefix& to, const Prefix& from) {
        float text = roundedClauseScore(from.text + price);
        if (text > to.text || (text == to.text && owner.prefersOriginal(edge, to.edge, doc))) {
          to = {text, 0, 0, edge};
        }
      }
    };
    Paths trace = paths;
    trace.rows = paths.places() + 1;
    PathStates states(paths.places() - lacks, lacks, true);
    auto last = followPaths(trace, states, prefixes, std::span<const Edge>(edges), Ops{*this, doc});
    chosen.clear();
    if (last[lacks].text != NO_MATCH) {
      walk((int32_t)paths.places(), chosen, states.count, lacks);
      std::ranges::reverse(chosen);
    }
  }

  // Whether the word of an edge may be left out in a field, if the ones beside it are in the same
  // run. A single letter of an unfinished word is too little, unless it is a word there.
  Pass passOf(const Edge& edge, size_t field, const TypedLayout::Word& geometry) const {
    const auto& typed = weight.getQuery().getTyped();
    if (edge.places != 1 || !typed.places[(size_t)edge.first].between || geometry.run < 0
        || geometry.origin != TypedLayout::Origin::ORIGINAL) return Pass::NEVER;
    return std::ranges::any_of(typed.words, [&](const auto& word) {
      return word.first == edge.first + 1 && word.places == 1 && word.unfinished
          && word.group == typed.fields[field].group && fuzzy_units::count(word.form) < 2;
    }) ? Pass::FINISHED : Pass::ANY;
  }
  bool mayPass(size_t edge) const {
    return !passes.empty() && std::ranges::any_of(passes.subspan(edge * fields.size(), fields.size()),
                                                  [](Pass pass) { return pass != Pass::NEVER; });
  }

  SlotShape fullSlot(std::span<const int32_t> path, size_t i, size_t field) const {
    size_t e = (size_t)path[i];
    const auto& geometry = plan.edges[e].geometry[field];
    Pass pass = passes.empty() ? Pass::NEVER : passes[e * fields.size() + field];
    if (pass != Pass::NEVER && (i == 0 || i + 1 == path.size()
        || plan.edges[(size_t)path[i - 1]].geometry[field].run != geometry.run
        || plan.edges[(size_t)path[i + 1]].geometry[field].run != geometry.run)) pass = Pass::NEVER;
    return {geometry, pass};
  }

  PathGeometry shorten(std::span<const int32_t> path, std::span<const int32_t> omitted) {
    const auto& query = weight.getQuery();
    const auto& layout = *query.getLayout();
    const auto& typed = query.getTyped();
    std::ranges::copy(layout.runs, shortenedRuns.begin());
    auto shapes = shortenedSlots.first(groupFields.size() * path.size());
    for (size_t g = 0; g < groupFields.size(); ++g) {
      if (groupFields[g] == NONE) continue;
      size_t f = (size_t)groupFields[g];
      auto byPlace = originalWords.subspan(g * paths.places(), paths.places());
      std::array<TypedLayout::Word, TypoQuery::MAX_OMISSIONS> removed;
      size_t count = 0;
      for (size_t i = 0; i < omitted.size(); ++i) {
        int32_t w = byPlace[(size_t)omitted[i]];
        if (w == NONE) continue;
        const auto& word = typed.words[(size_t)w];
        size_t covered = (size_t)word.places;
        // A wide original still occupies one position. Remove it only when
        // the sorted omissions include every place it covers.
        if (covered > omitted.size() - i || omitted[i + covered - 1] != word.end() - 1) continue;
        const auto& position = layout.words[(size_t)w];
        removed[count++] = position;
        --shortenedRuns[(size_t)position.run].end;
      }
      auto group = shapes.subspan(g * path.size(), path.size());
      for (size_t i = 0; i < path.size(); ++i) {
        auto slot = fullSlot(path, i, f);
        auto& geometry = slot.geometry;
        const auto original = geometry;
        for (const auto& position : std::span(removed).first(count)) {
          if (position.run != geometry.run) continue;
          geometry.first -= position.first < original.first;
          geometry.last -= position.first < original.last;
        }
        if (slot.pass != Pass::NEVER) {
          const auto& before = edges[(size_t)path[i - 1]];
          const auto& word = edges[(size_t)path[i]];
          if (before.first + before.places != word.first || word.first + word.places != edges[(size_t)path[i + 1]].first) {
            slot.pass = Pass::NEVER;
          }
        }
        group[i] = slot;
      }
    }
    return {shortenedRuns, shapes};
  }

  bool hasOriginal(const Row& row, size_t doc) const {
    for (size_t t = row.begin; t < row.end; ++t) {
      if (labels[t]->original && matches[t].exact.test(doc)) return true;
    }
    return false;
  }

  bool prefersOriginal(int32_t candidate, int32_t previous, size_t doc) const {
    if (previous < 0) return false;
    const auto& edge = edges[(size_t)candidate];
    const auto& before = edges[(size_t)previous];
    // The replay is comparing predecessors of the same end boundary.
    if (edge.first != before.first) return false;
    auto original = [&](const Edge& e) {
      return std::ranges::any_of(rows.subspan(e.begin, e.free - e.begin),
                                 [&](const Row& row) { return hasOriginal(row, doc); });
    };
    return original(edge) && !original(before);
  }

  bool hasOriginal(size_t edge, int32_t field, size_t lane, size_t doc) const {
    if (edges[edge].places == 1 && weight.getQuery().getTyped().places[(size_t)edges[edge].first].between) return true;
    for (size_t r = edges[edge].begin; r < edges[edge].end; ++r) {
      const auto& row = rows[r];
      if (row.field != field || !(row.lanes >> lane & 1)) continue;
      if (hasOriginal(row, doc)) return true;
    }
    return false;
  }

  double positionPostings(size_t field) const {
    double candidates = demand.expectedCandidates >= 0 ? demand.expectedCandidates : (double)demand.candidates;
    candidates = std::min(candidates, demand.scoredShare * segment.maxDoc());
    double windows = std::ceil((double)segment.maxDoc() / DocsEnumMeta::L1_DOCS);
    double covered = demand.expectedWindows >= 0 ? demand.expectedWindows : candidates;
    double fraction = std::min(covered, windows) / std::max(1.0, windows);
    double postings = 0;
    for (size_t t = 0; t < terms.size(); ++t) {
      const auto& a = *terms[t].alternative;
      if (a.field != (int32_t)field) continue;
      if (a.completion && !a.completion->segments.empty()) {
        // A prefix walk touches lists throughout its live windows, even
        // when only a few of their documents need a positional check.
        postings += fraction * (double)a.completion->segments[(size_t)segment.ord].terms.sum;
      } else {
        size_t lists = a.phrase ? labels[t]->label.row().size() : a.completion ? 2 : 1;
        postings += std::min(candidates, (double)a.docFreq(segment)) * (double)lists;
      }
    }
    return postings;
  }

  // The score of a lone completion, and the bonus of a word longer than the
  // typed one.
  float alone(float text, float bonus) const { return closeness::completeScore(text, lanes[0].factor, bonus); }
  float longerBonus(const Field& field, float u) const {
    return closeness::total(plan.weight, field.factor, times(field.shares.single.start, u));
  }

  void openField(size_t f) {
    auto& field = fields[f];
    const auto& info = weight.getField((int32_t)f);
    const auto& record = *info.segInfos.at(segment.ord);
    const auto& planned = plan.fields[f];
    field.source = postingClosenessSource(pool, plan.reader, segment, record, planned.ends,
                                          planned.begun, planned.hasBegun, planned.frequent, demand.candidates,
                                          plan.wordRows, planned.hasBegun ? positionPostings(f) : 0, plan.memory);
    field.source->batch(batchDocs);
    if (record.norms()) {
#ifndef NDEBUG
      info.assertNormsReady((size_t)segment.ord);
#endif
      field.norms = pool.make<NormsReader>(segment.postingsReader(), record);
      field.lengths.emplace(*field.norms);
    }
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

  // The link over a word that is left out is at most the two beside it, but for their rounding.
  float withLeftOut(float links) const {
    if (passes.empty()) return links;
    return links * (1.0f + 8.0f * (float)std::min<size_t>(paths.places(), 32768) * std::numeric_limits<float>::epsilon());
  }

  float fieldLimit(const Field& field, std::span<const ClosenessValue> values, bool frequent,
                   std::span<const TypedLayout::Run> runs) const {
    float most = 0.0f;
    for (size_t start = 0, end; start < slotBounds.size(); start = end) {
      const auto& first = slotBounds[start].geometry;
      end = start + 1;
      if (first.run < 0) continue;
      while (end < slotBounds.size() && slotBounds[end].geometry.run == first.run) ++end;
      float anywhere = 0.0f, chain = 0.0f, total = 0.0f, literal = 0.0f;
      int64_t width = 1 + (int64_t)first.first;
      int64_t passed = 0;  // positions that the words can take that may be left out
      bool complete = true, allLiteral = true, wideLiteral = false;
      for (size_t i = start; i < end; ++i) {
        const auto& slot = slotBounds[i];
        bool optional = slot.pass != Pass::NEVER;
        complete &= slot.present() || optional;
        allLiteral &= slot.literal != NO_MATCH || optional;
        wideLiteral |= slot.wideLiteral;
        total = roundedClauseScore(total + slot.price);
        if (!std::isfinite(total)) return std::numeric_limits<float>::infinity();
        if (slot.literal != NO_MATCH) literal = roundedClauseScore(literal + slot.literal);
        if (i == start) continue;
        const auto& before = slotBounds[i - 1];
        width += (int64_t)slot.geometry.first - before.geometry.last;
        if (optional) passed += (int64_t)slotBounds[i + 1].geometry.first - before.geometry.last - 1;
        // What is not there is left out. The two links of what is there are as good.
        if (optional && !slot.present()) continue;
        const auto& from = before.pass != Pass::NEVER && !before.present() ? slotBounds[i - 2] : before;
        if (from.present() && slot.present()) {
          float link = closeness::link(from.price, slot.price);
          chain = roundedClauseScore(chain + link);
          anywhere = std::max(anywhere, chain);
        } else chain = 0.0f;
      }
      most = std::max(most, withLeftOut(anywhere));
      if (!complete) continue;
      const auto& shares = field.shares.forRun(end - start > 1);
      most = std::max(most, times(shares.start, total));
      if (shares.whole == shares.start || !allLiteral) continue;
      const auto& run = runs[(size_t)first.run];
      width += (int64_t)run.end - 1 - slotBounds[end - 1].geometry.last;
      // The single-token width does not describe a run that can use a split.
      if (wideLiteral || values.empty() || std::ranges::any_of(values, [&](auto value) {
            int64_t size = (int64_t)value.end - value.start;
            return width - passed <= size && size <= width + frequent;
          })) {
        most = std::max(most, times(shares.whole, literal));
      }
    }
    return closeness::total(plan.weight, field.factor, most);
  }

  float positionalBonus(Field& field, const ProximityPlan::Field& planned,
                        std::span<const ClosenessSlot> ready, std::span<const ClosenessValue> values, size_t largest,
                        std::span<const TypedLayout::Run> runs) {
    kernel.resize(ClosenessScratch::BANKS * largest);
    leads.resize(values.size());
    auto lead = [&](int32_t start) { return field.source->frequentLead(start); };
    ClosenessField input{ready, runs, values, field.factor, field.shares, {}, plan.weight};
    if (planned.frequent && !planned.frequent->words.empty()) input.frequentLead.emplace(lead);
    return fieldCloseness(input, {kernel, leads});
  }

  float bonus(std::span<const int32_t> path, const PathGeometry& geometry, size_t lane, int32_t doc, size_t batchDoc,
              const BonusLimit& limit, float floor, Probe& probe, float previousScore = NO_MATCH) {
    float best = 0.0f;
    for (size_t f = 0; f < fields.size(); ++f) {
      Field& field = fields[f];
      if (field.factor == 0.0f || (path.size() == 1 && field.shares.single.whole == 0.0f)) continue;
      const auto* record = weight.getField((int32_t)f).segInfos.at(segment.ord);
      const auto& planned = plan.fields[f];
      slotBounds.clear();
      priced.clear();
      singleKinds.clear();
      auto shapes = geometry.slots;
      // Where a document lacks a word, everyday words alone earn nothing (see Rules::everydayCount).
      bool telling = shapes.empty();
      if (!shapes.empty()) shapes = shapes.subspan(field.group * path.size(), path.size());
      for (size_t i = 0; i < path.size(); ++i) {
        auto shape = shapes.empty() ? fullSlot(path, i, f) : shapes[i];
        const auto& edge = edges[(size_t)path[i]];
        SlotBound slot{.geometry = shape.geometry, .begin = priced.size(), .end = priced.size(), .pass = shape.pass};
        if (shape.geometry.run >= 0) {
          for (size_t r = edge.begin; r < edge.end; ++r) {
            const auto& row = rows[r];
            if (row.field != (int32_t)f || !(row.lanes >> lane & 1)) continue;
            for (size_t t = row.begin; t < row.end; ++t) {
              if (!matches[t].docs.test(batchDoc)) continue;
              const auto& alternative = *terms[t].alternative;
              if (alternative.free) continue;
              telling |= !alternative.everyday;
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
      if (priced.empty() || !telling) continue;
      bool frequent = planned.frequent && !planned.frequent->words.empty();
      auto keep = [&](float upper) {
        if (!std::isfinite(upper)) return true;
        if (upper <= best) return false;
        float bound = limit.score(upper);
        return bound > previousScore && !probe.cuts(bound, floor);
      };
      if (!keep(fieldLimit(field, {}, frequent, geometry.runs))) continue;
      field.source->row(doc);
      auto values = field.source->intervals();
      if (values.empty() || !keep(fieldLimit(field, values, frequent, geometry.runs))) continue;
      if (path.size() == 1 && values.size() == 1 && values[0].start == 0 && values[0].end == 1) {
        probe.singleton = true;
        const auto& typed = slotBounds[0].geometry;
        if (typed.run < 0 || typed.first != 0) continue;
        const auto& run = geometry.runs[(size_t)typed.run];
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
        int32_t widest = 0;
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
          widest = field.source->slot(labels, out);
        }
        largest = std::max(largest, out.size());
        slots.push_back({out, slot.geometry, slot.pass, widest});
      }
      best = std::max(best, positionalBonus(field, planned, slots, values, largest, geometry.runs));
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
      int32_t widest = field.source->slot(std::span(&offer, 1), out);
      probe.readPositions = true;
      ClosenessSlot slot{out, typed, Pass::NEVER, widest};
      float exact = positionalBonus(field, plan.fields[f], std::span(&slot, 1), values, out.size(),
                                    weight.getQuery().getLayout()->runs);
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
    // Each mixed part already includes the best factored price across readings.
    const BonusLimit limit{.text = paths.all() ? text : mixed, .reading = lanes[lane].factor, .mixed = !paths.all()};
    if (floor > 0.0f && closedLimit(text) != std::numeric_limits<float>::infinity()
        && probe.cuts(closedLimit(limit.score(0.0f)), floor)) return;
    probe.considered = true;
    auto single = directPrefix() ? singleBonus(doc, at, text, floor, probe) : std::optional<float>{};
    float b = single ? *single : bonus(path, {weight.getQuery().getLayout()->runs}, lane, doc, at, limit, floor, probe);
    float a = remaining(lane, at, limit.score(b));
    if (a > score && reading) *reading = lanes[lane].reading;
    score = std::max(score, a);
  }

  float finishLacking(size_t lacks, size_t at, float text, float floor, Probe& probe) {
    float score = scoreLacking(lacks, at, text);
    if (lacks > positionalOmissions || text == NO_MATCH) return score;
    if (shortLast && paths.places() - lacks == 2) {
      size_t before = paths.places() - 1;
      assert(paths.mayMiss(before));
      // The first predecessor at the last boundary is the omission. It wins
      // a tie, so the preceding text row tells whether this path can count.
      if (cells[before % paths.rows * states.count + lacks - 1][at] != text) return score;
    }
    // Each mixed part covers the factored tf-1 price of that part in every
    // reading. Allow for rounding before and after the reading factor.
    if (floor > 0.0f && std::isfinite(closedLimit(text))) {
      double roundoff = 8.0 * (double)(paths.places() + 1) * std::numeric_limits<float>::denorm_min()
          * (1.0 + mostReadingFactor) * (1.0 + plan.weight);
      double upper = (double)text * (1.0 + 1.02 * (double)plan.weight * mostLackingShare) + roundoff;
      if (probe.cuts(times(omissionFactors[lacks], (float)upper), floor)) return score;
    }
    chooseLacking(at, lacks);
    assert(!chosen.empty());
    std::array<int32_t, TypoQuery::MAX_OMISSIONS> omitted;
    size_t count = 0;
    int32_t p = 0;
    for (int32_t e : chosen) {
      const auto& edge = edges[(size_t)e];
      while (p < edge.first) omitted[count++] = p++;
      p += edge.places;
    }
    while ((size_t)p < paths.places()) omitted[count++] = p++;
    assert(count == lacks);
    auto geometry = shorten(chosen, std::span(omitted).first(count));
    for (size_t l = 0; l < lanes.size(); ++l) {
      auto prices = edgePrices.subspan(l * edges.size(), edges.size());
      if (!std::ranges::all_of(chosen, [&](int32_t e) { return prices[(size_t)e].text[at] != NO_MATCH; })) continue;
      probe.considered = true;
      float b = bonus(chosen, geometry, l, batchDocs[at], at,
                      {.text = text, .reading = lanes[l].factor, .omission = omissionFactors[lacks], .mixed = true},
                      floor, probe, score);
      score = std::max(score, scoreLacking(lacks, at, closeness::mixedScore(text, lanes[l].factor, b)));
    }
    return score;
  }

  template<bool Witness>
  void priceText(const int32_t* docs, size_t size) {
    for (auto& hit : matches) hit = {};
    if constexpr (Witness) for (auto& row : rowWitness) std::fill_n(row.begin(), size, NONE);
    for (auto& part : parts) std::fill_n(part.begin(), size, NO_MATCH);
    resetRemains(size);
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
    int64_t passed = 0;  // positions that the words can take that may be left out
    for (size_t place = 0; place < straight.size(); ++place) {
      const int32_t e = straight[place];
      const auto& slot = plan.edges[(size_t)e].geometry[0];
      if (slot.run != first.run || slot.first <= before || slot.first != slot.last) return nullptr;
      if (mayPass((size_t)e)) {
        passed += (int64_t)plan.edges[(size_t)straight[place + 1]].geometry[0].first - before - 1;
      }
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
    fill(0, span - passed, 0.0f);
    fill(span - passed, aligned - passed, share.exact);
    fill(aligned - passed, saturated, share.start);
    shares->any.back() = std::max(H, share.start);
    shares->literal = shares->any;
    auto allowWhole = [&](int64_t code) {
      if ((uint64_t)code <= (uint64_t)saturated) {
        auto& limit = shares->literal[(size_t)code];
        limit = std::max(limit, share.whole);
      }
    };
    for (int64_t code = width - passed; code <= (int64_t)width + lead; ++code) allowWhole(code);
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
        if (mayPass((size_t)e)) continue;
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
        fields(pool.make_span<Field>(plan.fields.size())), boundValues(pool.make_span<Floats>(edges.size())),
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
      field.group = (size_t)weight.getQuery().getTyped().fields[f].group;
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
    if (std::ranges::any_of(weight.getQuery().getTyped().places, [](const auto& place) { return place.between; })) {
      passes = pool.make_span<Pass>(edges.size() * fields.size());
      for (size_t e = 0; e < edges.size(); ++e) {
        for (size_t f = 0; f < fields.size(); ++f) {
          passes[e * fields.size() + f] = passOf(edges[e], f, plan.edges[e].geometry[f]);
        }
      }
    }
    auto kept = pool.make_span<Original>(originalPaths.size());
    for (size_t i = 0; i < kept.size(); ++i) {
      auto& [path, literalFields] = originalPaths[i];
      kept[i] = {pool.copy_span(std::span(path)), pool.copy_span(std::span(literalFields))};
    }
    originals = kept;
    if (paths.omissions > 0 && paths.places() > 2 && mostFieldFactor > 0.0f
        && weight.getQuery().getProximity()->missing) {
      const auto& typed = weight.getQuery().getTyped();
      // Count letters after analysis because the analyzed beginning is what costs time to look up.
      shortLast = std::ranges::any_of(typed.words, [&](const auto& word) {
        return word.kind != TypedWords::Word::Kind::JOIN && word.places == 1 && word.unfinished
            && (size_t)word.end() == paths.places() && fuzzy_units::count(word.form) == 1;
      });
      size_t last = paths.places() - 1;
      size_t least = shortLast && !paths.mayMiss(last) ? 3 : 2;
      positionalOmissions = std::min(paths.omissions, paths.places() - least);
    }
    if (positionalOmissions > 0) {
      const auto& typed = weight.getQuery().getTyped();
      const auto& layout = *weight.getQuery().getLayout();
      size_t groups = (size_t)std::ranges::max(typed.fields, {}, &TypedWords::Field::group).group + 1;
      groupFields = pool.make_span<int32_t>(groups);
      std::ranges::fill(groupFields, NONE);
      originalWords = pool.make_span<int32_t>(groups * paths.places());
      std::ranges::fill(originalWords, NONE);
      for (size_t w = 0; w < typed.words.size(); ++w) {
        if (layout.words[w].origin != TypedLayout::Origin::ORIGINAL) continue;
        const auto& word = typed.words[w];
        auto& index = originalWords[(size_t)word.group * paths.places() + (size_t)word.first];
        assert(index == NONE);
        index = (int32_t)w;
      }
      shortenedRuns = pool.make_span<TypedLayout::Run>(layout.runs.size());
      shortenedSlots = pool.make_span<SlotShape>(groups * (paths.places() - 1));
      for (size_t f = 0; f < fields.size(); ++f) {
        if (fields[f].factor == 0.0f) continue;
        groupFields[fields[f].group] = (int32_t)f;
        mostLackingShare = std::max(mostLackingShare, (double)fields[f].factor * fields[f].shares.multiple.whole);
      }
      for (const auto& lane : lanes) mostReadingFactor = std::max(mostReadingFactor, lane.factor);
    }
    prefixes = pool.make_span<Prefix>((paths.places() + 1) * (positionalOmissions + 1));
    boundStates = pool.make_span<Bound>(paths.rows * (positionalOmissions + 1));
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

  std::span<float> candidatePriceBuffer(size_t size) {
    candidateScores.resize(size);
    return candidateScores;
  }

  template<bool DocFloors = false>
  size_t score(const int32_t* docs, int32_t n, float* scores, const Limits& limits, float floor,
               uint8_t* omitted = nullptr, bool known = false, Reading* readings = nullptr,
               const float* floors = nullptr) {
    assert(n > 0 && n <= BATCH);
    bool allLacking = paths.omissions > 0 && known && omitted
        && std::ranges::all_of(std::span(omitted, (size_t)n), [](uint8_t lacks) { return lacks > 0; });
    if (allLacking && tie == 0.0f && (positionalOmissions == 0
        || std::ranges::none_of(std::span(omitted, (size_t)n), [&](uint8_t k) { return k <= positionalOmissions; }))) {
      Prices::score(docs, n, scores, limits, NO_MATCH, omitted, known, readings);
      if (SkipStats::enabled) SkipStats::proximityTextCuts += n;
      return 0;
    }
    if (SkipStats::enabled) SkipStats::typoDocsScored += n;
    pollReadRequest();
    size_t size = (size_t)n;
    batchDocs = {docs, size};
    for (Field& field : fields) {
      if (field.source) field.source->batch(batchDocs);
    }
    if (fixedPath || allLacking) priceText<false>(docs, size);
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
      Probe probe;
      if constexpr (DocFloors) probe.coarse = floor;
      if (paths.omissions > 0 && known && omitted && omitted[i] > 0) {
        scores[i] = finishLacking(omitted[i], i, missing[omitted[i]][i], minimum, probe);
        if (SkipStats::enabled) probe.record(scores[i] != NO_MATCH);
        if constexpr (DocFloors) savedByPath += probe.saved;
        continue;
      }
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
          if (literalText == NO_MATCH) continue;
          finishPath(original.path, l, literalText, docs[i], i, scores[i], minimum, probe, readings ? &readings[i] : nullptr);
        }
      }
      if (paths.all() && !completePath && scores[i] == NO_MATCH && !missing.empty()) {
        size_t lacks = 1;
        while (lacks < paths.omissions && missing[lacks][i] == NO_MATCH) ++lacks;
        scores[i] = finishLacking(lacks, i, missing[lacks][i], minimum, probe);
        if (omitted) omitted[i] = (uint8_t)lacks;
        if (SkipStats::enabled) probe.record(scores[i] != NO_MATCH, tableBound && beforeFacts.test(i));
      } else {
        if (omitted) omitted[i] = 0;
        if (SkipStats::enabled) probe.record(completePath, tableBound && !completePath && beforeFacts.test(i));
      }
      if constexpr (DocFloors) savedByPath += probe.saved;
    }
    return std::max(savedByBatch, savedByPath);
  }
};
