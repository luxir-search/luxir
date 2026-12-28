// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The documents of one spelling, window by window and ascending.
struct SpellingDocs {
  using Bits = WindowBits;

  const TermsEnum::PostingsState* state;
  Query::Weight* phrase;
  DocSet* counted;  // of the phrase
  DocsOnlyEnum* docs = nullptr;
  PhraseQuery::AnyScorer* pairs = nullptr;
  QueryPrep::DocSetScorer* known = nullptr;
  CompletionState* expansion;
  bool free;

  SpellingDocs() = default;
  SpellingDocs(const TypoWeight::Alternative& a, IndexReader::Segment& segment, CompletionStates states)
      : state(a.phrase == nullptr && !a.completion ? a.info->docsState((size_t)segment.ord) : nullptr),
        phrase(a.phrase), counted(a.phrase ? a.docs(segment.ord) : nullptr),
        expansion(a.completion ? &states[a.completion->slot] : nullptr), free(a.free) {}

  int32_t firstUnread() const { return state != nullptr ? DocsOnlyEnum::firstDocLowerBound(*state) : 0; }

  void reset() {
    assert(phrase == nullptr);
    if (docs != nullptr) docs->reset();
    if (expansion) expansion->reset();
  }

  // Reads a term's documents of [from, to), or those of them that are possible, and returns the
  // next one or one before it. From here on a match with it has one of so many places that lead
  // beside its own, if it is told.
  int32_t read(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const Query::Demand& demand,
               Query::SupplierExecutionMode mode, Bits& bits, int32_t base, int32_t from, int32_t to,
               const Bits* possible = nullptr, size_t leads = 0) {
    if (state == nullptr) return readOther(pool, weight, segment, demand, mode, bits, base, from, to, possible, leads);
    if (state->docsEnd == state->docsStart) {
      int32_t bit = state->pulsedDoc - base;
      if (state->pulsedDoc >= from) bits[bit >> 6] |= 1ULL << (bit & 63);
      return END;
    }
    if (docs == nullptr) docs = pool.make<DocsOnlyEnum>(*state);
    DocsOnlyEnum& list = *docs;
    int32_t doc = list.docId();
    if (doc < from) doc = list.advance(from);
    if (doc >= to) return doc;
    list.intoBitSet(bits, base, to);
    // It stops on the last document before to.
    return list.docId() == END ? END : list.nextDoc();
  }

  // Of a free one only the documents matter that have nothing else in its place, and positions are
  // read. Takes what the groups up to its own already have of a window out of what is possible.
  // Those before it are allowed, or cost less, wherever its own does.
  template<class Groups, class Group>
  static void leaveOthers(const Groups& groups, const Group& own, size_t words, Bits& possible) {
    for (const Group& group : groups) {
      if (group.any) for (size_t w = 0; w < words; w++) possible[w] &= ~(*group.bits)[w];
      if (&group == &own) break;
    }
  }

private:
  // Not of a list, which is what most windows read.
  [[gnu::noinline]] int32_t readOther(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment,
                                      const Query::Demand& demand, Query::SupplierExecutionMode mode, Bits& bits,
                                      int32_t base, int32_t from, int32_t to, const Bits* possible, size_t leads) {
    if (expansion) return expansion->read(pool, weight, segment, demand, mode, bits, base, from, to, possible, leads);
    if (pairs == nullptr && counted == nullptr) pairs = (PhraseQuery::AnyScorer*)phrase->createScorer(pool, segment);
    if (counted == nullptr && possible == nullptr) return pairs->membershipScan(from, to, bits.data(), base);
    if (counted != nullptr && known == nullptr) known = pool.make<QueryPrep::DocSetScorer>(counted, segment.maxDoc());
    // A document has to be in all of these. Positions are read last.
    for (int32_t doc = from;; doc++) {
      for (int32_t before = -1; before != doc;) {
        before = doc;
        if (possible != nullptr && (doc = nextIn(*possible, base, doc, to)) >= to) return to;
        if (known != nullptr) doc = known->docId() < doc ? known->advance(doc) : known->docId();
        if (pairs != nullptr && doc < to) {
          doc = pairs->approximationDocId() < doc ? pairs->approximationAdvance(doc) : pairs->approximationDocId();
        }
        if (doc >= to) return doc;
      }
      if (pairs == nullptr || pairs->matches()) bits[(size_t)(doc - base) >> 6] |= 1ULL << ((doc - base) & 63);
    }
  }
};

// What the documents of a window have of the places, from cursors that read no
// frequencies. The places that fewest documents have are read first, and the others
// only as far as there still is a document that may match.
class Matches {
public:
  static constexpr int32_t WINDOW_SIZE = DocsEnumMeta::L1_DOCS;
  using Bits = SpellingDocs::Bits;

  // The places that documents may have by any of these readings, and how many of them
  // they may lack. They have one of the places that lead, those that fewest documents have: one
  // more than they may lack, or fewer if the others are not worth enough without them. Each
  // window has some, so they fit in a register.
  struct Wanted {
    uint64_t readings : 8;
    uint64_t omissible : 28;
    uint64_t leads : 28;

    Wanted(uint8_t readings = 0, size_t omissible = 0, size_t leads = 0)
        : readings(readings), omissible(omissible & 0xfffffff), leads(leads & 0xfffffff) {}
  };

public:
  // The terms of an edge that the same readings allow, or a single term if the scorer needs
  // the masks of each. divide() tells those apart that are priced differently.
  enum class GroupBy { READINGS, TERM };
  struct Group {
    uint8_t readings;
    size_t begin;
    size_t end;
    int64_t docs;        // that they have, added up
    Bits* bits;
    int64_t run = 0;     // the last one it was read for
    int64_t window = 0;  // the one of that run
    bool any = false;    // whether it may have a document in the window
    int32_t next = 0;    // no unread document is before it
    std::span<const TypoWeight::Alternative* const> alternatives;  // of its terms
  };

private:
  struct Edge {
    int32_t first;
    int32_t places;
    std::span<Group> groups;
    size_t source;  // in the weight
    size_t rank;    // of its places, by how few documents have them: the first one

    int32_t end() const { return first + places; }
  };

  struct Place {
    std::span<Edge*> edges;  // that cover it
    bool needed;
    size_t at;
  };

  // How far a place was read by these readings: no document before this one is left.
  struct Reached {
    int32_t next = 0;
    uint8_t readings = 0;
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  const Query::Demand& demand;
  Query::SupplierExecutionMode mode;
  std::span<SpellingDocs> terms;
  std::span<int32_t> next;  // by term: no unread document is before it
  std::span<Edge> edges;    // ordered as in the weight
  std::span<Place> typed;   // as in the query
  std::span<Reached> reached;  // by place
  const bool needs;         // whether any is needed
  // By the readings that are wanted, made for the first window: the one that fewest
  // documents have first.
  std::array<std::span<Place>, ALL_READINGS + 1> places = {};
  Paths paths;
  PathStates states;
  std::span<Bits> cells;    // of the paths
  std::span<Bits> lacking;  // the documents that lack at most so many of the places read so far
  Bits* covered;
  Bits* part;
  Wanted rest;  // from the window on
  // Of the window. What is read of it adds up over its runs.
  int64_t window = 0;
  int32_t base = 0;
  size_t words = 0;
  bool joined = false;  // some may have a join
  // Of the run that was read last.
  int64_t run = 0;
  Wanted wanted;
  std::span<const Place> ordered;
  bool none = false;    // no document of it can match

  // Free ones are the last.
  static auto pricedLike(const TypoWeight::Alternative& a) {
    return a.free ? std::tuple(true, 0, false) : std::tuple(false, a.field, a.completion != nullptr);
  }
  static auto pricedAlike(const Group& group) {
    return group.alternatives | std::views::chunk_by([](const auto* a, const auto* b) { return pricedLike(*a) == pricedLike(*b); });
  }

  // The places that lead beside an edge are the same ones, or it may lack one more of them.
  size_t leadsBeside(const Edge& edge) const { return edge.rank >= rest.leads ? rest.leads : rest.omissible + 1; }

  // Apart from the loop over the terms, most of which have nothing in a window.
  [[gnu::noinline]] void read(size_t term, const Edge& edge, Group& group, int32_t from, int32_t to, const Bits* possible) {
    if (!group.any) std::fill_n(group.bits->begin(), words, 0);
    group.any = true;
    Bits left;
    if (terms[term].free) {
      if (possible) std::copy_n(possible->begin(), words, left.begin());
      else std::fill_n(left.begin(), words, ~0ULL);
      SpellingDocs::leaveOthers(edge.groups, group, words, left);
      possible = &left;
    }
    next[term] = terms[term].read(pool, weight, segment, demand, mode, *group.bits, base, from, to, possible, leadsBeside(edge));
  }

  void read(const Edge& edge, Group& group, int32_t from, int32_t to, const Bits* possible) {
    group.run = run;
    if (group.window != window) group.any = false;
    group.window = window;
    if (group.next >= to) return;
    group.next = END;
    for (size_t t = group.begin; t < group.end; t++) {
      if (next[t] < to) read(t, edge, group, from, to, possible);
      group.next = std::min(group.next, next[t]);
    }
  }

  // Reads what a place has by the wanted readings. Where others were read before, what those
  // have left is possible: an edge that covers several places is read for the first one, when
  // no less was.
  void read(const Place& place, int32_t from, int32_t to, const Bits* possible) {
    int32_t after = END;
    for (Edge* edge : place.edges) {
      for (Group& group : edge->groups) {
        if (!(group.readings & wanted.readings)) continue;
        if (group.run != run) {
          read(*edge, group, from, to, possible);
          joined |= group.any && edge->places > 1;
        }
        after = std::min(after, group.next);
      }
    }
    reached[place.at] = {after, (uint8_t)wanted.readings};
  }

  // These get the number of words by value. The member has the type of what is written, and
  // would be read again for each word.
  static void add(Bits& to, const Bits& from, size_t words) {
    for (size_t w = 0; w < words; w++) to[w] |= from[w];
  }
  static void keep(Bits& to, const Bits& from, size_t words) {
    for (size_t w = 0; w < words; w++) to[w] &= from[w];
  }

  // Adds what was read of an edge by any of these readings, and says if there is any.
  bool add(const Edge& edge, uint8_t readings, Bits& to) const {
    bool any = false;
    for (const Group& group : edge.groups) {
      if (group.window != window || !group.any || !(group.readings & readings)) continue;
      add(to, *group.bits, words);
      any = true;
    }
    return any;
  }

  // The documents that have a place.
  void cover(const Place& place, uint8_t readings, Bits& to) const {
    std::fill_n(to.begin(), words, 0);
    for (const Edge* edge : place.edges) add(*edge, readings, to);
  }

  // Shrinks [from, to) to the documents found there, false if there are none. Of the
  // window nothing is found behind it, but there may be some of the runs before.
  bool narrow(const Bits& bits, int32_t& from, int32_t& to) const {
    size_t first = (size_t)(from - base) >> 6;
    size_t last = (size_t)(to - 1 - base) >> 6;
    uint64_t found = bits[first] & ~0ULL << ((from - base) & 63);
    while (found == 0) {
      if (first == last) return false;
      found = bits[++first];
    }
    while (bits[last] == 0) last--;
    from = base + (int32_t)(first * 64) + std::countr_zero(found);
    to = base + (int32_t)(last * 64) + 64 - std::countl_zero(bits[last]);
    return true;
  }

  // The documents of each state that have a path by these readings.
  std::span<Bits> follow(const PathStates& states, uint8_t readings) {
    struct Ops {
      const Matches& m;
      uint8_t readings;

      void begin(Bits& cell, bool any) { std::fill_n(cell.begin(), m.words, any ? ~0ULL : 0); }
      void join(Bits& to, const Bits& from) { add(to, from, m.words); }
      bool open(const Edge& edge) {
        std::fill_n(m.part->begin(), m.words, 0);
        return m.add(edge, readings, *m.part);
      }
      void take(Bits& to, const Bits& from) {
        for (size_t w = 0, count = m.words; w < count; w++) to[w] |= from[w] & (*m.part)[w];
      }
    };
    return followPaths(paths, states, cells, std::span<const Edge>(edges), Ops{*this, readings});
  }

  std::span<const Place> placesBy(uint8_t readings) {
    if (!places[readings].empty()) return places[readings];
    std::vector<int64_t> docs(typed.size());
    for (const Edge& edge : edges) {
      int64_t inEdge = 0;
      for (const Group& group : edge.groups) inEdge += group.readings & readings ? group.docs : 0;
      for (int32_t p = edge.first; p < edge.end(); p++) docs[(size_t)p] += inEdge;
    }
    std::vector<int32_t> order(typed.size());
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, {}, [&](int32_t p) { return docs[(size_t)p]; });
    return setOrder(readings, order);
  }

  std::span<const Place> setOrder(uint8_t readings, std::span<const int32_t> order) {
    auto ordered = pool.make_span<Place>(typed.size());
    std::ranges::transform(order, ordered.begin(), [&](int32_t p) { return typed[(size_t)p]; });
    return places[readings] = ordered;
  }

  // Each edge adds itself to its places: there can be a great many of both.
  void findPlaces() {
    std::vector<size_t> begin(paths.places() + 1);
    for (const Edge& edge : edges) {
      for (int32_t p = edge.first; p < edge.end(); p++) begin[(size_t)p + 1]++;
    }
    std::partial_sum(begin.begin(), begin.end(), begin.begin());
    auto covering = pool.make_span<Edge*>(begin.back());
    typed = pool.make_span<Place>(paths.places());
    reached = pool.make_span<Reached>(paths.places());
    for (size_t p = 0; p < typed.size(); p++) {
      typed[p] = {covering.subspan(begin[p], begin[p + 1] - begin[p]), !paths.mayMiss(p), p};
    }
    for (Edge& edge : edges) {
      for (int32_t p = edge.first; p < edge.end(); p++) covering[begin[(size_t)p]++] = &edge;
    }
  }

public:
  Matches(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const Query::Demand& demand,
          Query::SupplierExecutionMode mode, CompletionStates expansions, GroupBy by)
      : pool(pool), weight(weight), segment(segment), demand(demand), mode(mode), needs(Paths(weight.getQuery()).needs()),
        paths(weight.getQuery()), states(paths), covered(pool.make<Bits>()), part(pool.make<Bits>()) {
    std::vector<SpellingDocs> present;
    edges = pool.make_span<Edge>(weight.getEdges().size());
    size_t kept = 0;
    std::vector<const TypoWeight::Alternative*> alternatives;
    std::vector<Group> groups;
    for (const TypoWeight::Edge& from : weight.getEdges()) {
      alternatives.clear();
      groups.clear();
      for (const auto& a : from.alternatives) {
        if (a.docFreq(segment) > 0) alternatives.push_back(&a);
      }
      if (alternatives.empty()) continue;
      if (by == GroupBy::TERM) std::ranges::stable_sort(alternatives, {}, &TypoWeight::Alternative::priceOrder);
      else std::ranges::stable_sort(alternatives, {}, [](const auto* a) { return std::pair(a->from, pricedLike(*a)); });
      std::span<const TypoWeight::Alternative* const> sorted = pool.copy_span(std::span<const TypoWeight::Alternative* const>(alternatives));
      auto together = [by](const auto* a, const auto* b) { return by == GroupBy::READINGS && a->from == b->from; };
      for (auto alike : sorted | std::views::chunk_by(together)) {
        Group& group = groups.emplace_back(Group{.readings = allowedFrom(alike[0]->from), .begin = present.size(), .end = 0,
                                                 .docs = 0, .bits = pool.make<Bits>(), .alternatives = alike});
        for (const auto* a : alike) {
          present.emplace_back(*a, segment, expansions);
          group.docs += a->docFreq(segment);
        }
        group.end = present.size();
      }
      edges[kept++] = {from.first, from.places, pool.copy_span(std::span(groups)), (size_t)(&from - weight.getEdges().data()), 0};
      paths.reachBack(from.places);
    }
    edges = edges.first(kept);
    findPlaces();
    auto order = weight.placesByCost(segment);
    setOrder(ALL_READINGS, order);
    auto ranks = weight.ranksOfEdges(order);
    for (Edge& edge : edges) edge.rank = ranks[edge.source];
    terms = pool.copy_span(std::span(present));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), &SpellingDocs::firstUnread);
    if (paths.joins() || !states.byOmitted) cells = pool.make_span<Bits>(paths.rows * states.count);
    lacking = pool.make_span<Bits>(states.byOmitted ? states.count : 1);
  }

  // How many groups there are if divided.
  size_t countPricedAlike() const {
    size_t count = 0;
    for (const Edge& edge : edges) {
      for (const Group& group : edge.groups) count += (size_t)std::ranges::distance(pricedAlike(group));
    }
    return count;
  }

  // From the next window on, a group has only terms that are priced alike.
  void divide() {
    for (Edge& edge : edges) {
      std::vector<Group> parts;
      for (const Group& group : edge.groups) {
        Group part = group;
        for (auto alike : pricedAlike(group)) {
          part.end = part.begin + alike.size();
          part.alternatives = alike;
          part.docs = 0;
          for (const auto* a : alike) part.docs += a->docFreq(segment);
          part.next = 0;
          parts.push_back(part);
          part.begin = part.end;
          part.bits = pool.make<Bits>();
        }
      }
      if (parts.size() > edge.groups.size()) edge.groups = pool.copy_span(std::span(parts));
    }
  }

  // What a document may have at most.
  Wanted widest() const { return {ALL_READINGS, paths.omissible(), paths.omissible() + 1}; }

  // Begins a window, bit 0 being start. Windows ascend, and from this one on no more is wanted
  // than the rest.
  void begin(int32_t start, int32_t end, Wanted rest) {
    assert(start < end && end - start <= WINDOW_SIZE);
    this->rest = rest;
    window++;
    base = start;
    words = (size_t)(end - start + 63) >> 6;
    joined = false;
  }

  // Reads the documents of [from, to) that may be wanted. A window is read in one run or
  // several ascending ones, which all want the same.
  void read(Wanted what, int32_t from, int32_t to) {
    assert(base <= from && from < to && (size_t)(to - base) <= words * 64);
    run++;
    wanted = what;
    ordered = placesBy(wanted.readings);
    none = false;
    // Of so many places a match has one. Behind them, or a needed one, there are only
    // the documents that have some. Only splits are read for the fewer ones that lead.
    const size_t first = wanted.omissible + 1;
    const size_t most = states.byOmitted ? wanted.omissible : 0;
    if (!states.byOmitted) std::fill_n(lacking[0].begin(), words, 0);
    bool narrows = false;
    for (size_t p = 0; p < ordered.size(); p++) {
      if (narrows && !narrow(lacking[most], from, to)) {
        none = true;
        break;
      }
      const Place& place = ordered[p];
      bool needed = place.needed || wanted.omissible == 0;
      read(place, from, to, narrows ? &lacking[most] : nullptr);
      if (!states.byOmitted) {
        if (p < first) for (const Edge* edge : place.edges) add(*edge, wanted.readings, lacking[0]);
        narrows = p + 1 >= first;
        continue;
      }
      if (p == 0) {
        cover(place, wanted.readings, lacking[0]);
        for (size_t k = 1; k <= most; k++) {
          if (needed) std::copy_n(lacking[0].begin(), words, lacking[k].begin());
          else std::fill_n(lacking[k].begin(), words, ~0ULL);
        }
      } else {
        cover(place, wanted.readings, *covered);
        for (size_t k = most; k > 0; k--) {
          keep(lacking[k], *covered, words);
          if (!needed) add(lacking[k], lacking[k - 1], words);
        }
        keep(lacking[0], *covered, words);
      }
      narrows |= needed || p + 1 >= first;
    }
  }

  // The first document that may be one of these, if all before to are done: to, or a later one
  // if the places were read as far as that.
  int32_t nextOf(Wanted what, int32_t to) {
    const size_t first = what.omissible + 1;
    int32_t lead = END;
    size_t p = 0;
    for (const Place& place : placesBy(what.readings)) {
      bool needed = place.needed || what.omissible == 0;
      if (needed || p < first) {
        const Reached& by = reached[place.at];
        int32_t next = (what.readings & ~by.readings) == 0 ? by.next : 0;
        if (needed) to = std::max(to, next);
        lead = std::min(lead, next);
      }
      if (++p == first) to = std::max(to, lead);
      if (p >= first && !needs && what.omissible > 0) break;
    }
    return to;
  }

  // Adds the documents that have all places by one of these readings.
  void addComplete(uint8_t readings, Bits& to) {
    if (none) return;
    readings = std::bit_floor(readings);
    if (!joined && std::has_single_bit(readings) && readings == std::bit_floor(wanted.readings)) {
      return add(to, lacking[0], words);
    }
    for (; readings != 0; readings &= (uint8_t)(readings - 1)) {
      uint8_t reading = (uint8_t)(readings & -readings);
      if (joined) {
        add(to, follow(PathStates(paths.places(), 0, true), reading)[0], words);
        continue;
      }
      Bits all;
      all.fill(~0ULL);
      for (const Place& place : ordered) {
        cover(place, reading, *covered);
        keep(all, *covered, words);
      }
      add(to, all, words);
    }
  }

  // Adds the documents that have as many places as they need, each by any reading.
  void addEnough(Bits& to) {
    if (none) return;
    if (!joined && states.byOmitted) return add(to, lacking[wanted.omissible], words);
    std::span<const Bits> last = follow(states, wanted.readings);
    for (size_t s = states.enough(); s < states.count; s++) add(to, last[s], words);
  }

  // Adds the documents that are not complete, by how many places they lack.
  void addLacking(const Bits& complete, std::span<Bits, TypoQuery::MAX_OMISSIONS> to) {
    if (none) return;
    size_t most = wanted.omissible;
    std::span<const Bits> reached = lacking;
    if (joined) {
      reached = follow(PathStates(paths.places() - most, most, true), wanted.readings);
    }
    Bits left;
    for (size_t w = 0; w < words; w++) left[w] = ~complete[w] & lacking[most][w];
    for (size_t k = 1; k <= most; k++) {
      const Bits& some = reached[k];
      Bits& out = to[k - 1];
      const size_t count = words;
      for (size_t w = 0; w < count; w++) {
        out[w] |= some[w] & left[w];
        left[w] &= ~some[w];
      }
    }
  }

  // Calls fn(edge of the weight, first place, places, group).
  template <class Fn>
  void forGroups(Fn&& fn) const {
    for (const Edge& edge : edges) {
      for (const Group& group : edge.groups) fn(edge.source, edge.first, edge.places, group);
    }
  }

  // The documents of a group in the window, or null if there are none.
  const Bits* bitsOf(const Group& group) const { return group.window == window && group.any ? group.bits : nullptr; }

  // One gathered place with a group per term, in price order.
  const Bits* termBits(size_t term) const {
    assert(typed.size() == 1 && edges.size() == 1);
    return bitsOf(edges.front().groups[term]);
  }

  void reset() {
    for (Edge& edge : edges) {
      for (Group& group : edge.groups) group.next = 0;
    }
    std::ranges::fill(reached, Reached{});
    for (size_t t = 0; t < terms.size(); t++) {
      next[t] = terms[t].firstUnread();
      terms[t].reset();
    }
  }
};
