// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// See MatchCounts.
namespace match_counts {

using Range = MatchCounts::Range;
using Ranges = MatchCounts::Ranges;
constexpr int64_t NO_WAY = MatchCost::NO_WAY;
constexpr int64_t MISSING = MatchCost::of(MatchKey::MISSING, 1);

constexpr int64_t plus(int64_t a, int64_t b) { return std::min(a + b, NO_WAY); }

// The counts of one list of words. Each edge has its spellings in groups by what they
// cost, the cheapest first, and a document takes the first one that has it. The scorer has other
// groups: its price is by readings, which say less.
class WordsReader final : public MatchCounts::Reader {
  static constexpr int32_t FIRST_WINDOW = 256;

  struct Group {
    int64_t cost;
    size_t begin, end;     // of the terms
    Matches::Bits* bits = nullptr;
    bool any = false;      // whether it may have a document of the window
    int32_t next = 0;      // no unread document is before it
  };

  struct Edge {
    int32_t first;
    int32_t places;
    int64_t otherwise;     // for a document that no group has
    std::span<Group> groups;
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  const Query::Demand demand;
  Paths paths;
  PathStates states;
  std::span<Edge> edges;   // ordered as in the weight
  std::span<SpellingDocs> terms;
  std::span<int32_t> next; // by term: no unread document is before it
  std::span<int64_t> cells;  // of the paths, unless each place stands for itself
  int64_t always = 0;      // places that cost each document the same
  int32_t windowStart = 0;
  int32_t windowEnd = 0;
  int32_t windowSize = 0;

  void fillWindow(int32_t from, int32_t last) {
    windowSize = from - windowEnd < windowSize ? std::min(windowSize * 4, Matches::WINDOW_SIZE) : FIRST_WINDOW;
    int64_t end = (int64_t)from + (last - from >= windowSize ? Matches::WINDOW_SIZE : windowSize);
    windowStart = from;
    windowEnd = (int32_t)std::min<int64_t>(end, segment.maxDoc());
    size_t words = (size_t)(windowEnd - windowStart + 63) >> 6;
    for (Edge& edge : edges) {
      for (Group& group : edge.groups) {
        group.any = false;
        if (group.next >= windowEnd) continue;
        group.next = END;
        for (size_t t = group.begin; t < group.end; t++) {
          if (next[t] < windowEnd) {
            if (!group.any) std::fill_n(group.bits->begin(), words, 0);
            group.any = true;
            next[t] = terms[t].read(pool, weight, segment, demand, Query::SupplierExecutionMode::ORDINARY,
                                    *group.bits, windowStart, from, windowEnd);
          }
          group.next = std::min(group.next, next[t]);
        }
      }
    }
  }

  int64_t tooMany() const { return (int64_t)(paths.omissible() + 1) * MISSING; }

  int64_t costOf(const Edge& edge, int32_t doc) const {
    size_t bit = (size_t)(doc - windowStart);
    for (const Group& group : edge.groups) {
      if (group.any && ((*group.bits)[bit >> 6] >> (bit & 63) & 1) != 0) return group.cost;
    }
    return edge.otherwise;
  }

  int64_t cheapestPath(int32_t doc) {
    struct Ops {
      const WordsReader& r;
      int32_t doc;
      int64_t cost = 0;

      void begin(int64_t& cell, bool any) { cell = any ? 0 : NO_WAY; }
      void join(int64_t& to, int64_t from) { to = std::min(to, from); }
      bool open(const Edge& edge) { return (cost = r.costOf(edge, doc)) != NO_WAY; }
      void take(int64_t& to, int64_t from) { to = std::min(to, plus(from, cost)); }
    };
    std::span<const int64_t> last = followPaths(paths, states, cells, std::span<const Edge>(edges), Ops{*this, doc});
    int64_t cost = NO_WAY;
    for (size_t s = states.enough(); s < states.count; s++) {
      cost = std::min(cost, last[s] + (paths.all() ? (int64_t)s * MISSING : 0));
    }
    return cost;
  }

public:
  WordsReader(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, bool matched, MatchKey finest,
              const Query::Demand& demand)
      : pool(pool), weight(weight), segment(segment), demand(demand), paths(weight.getQuery()), states(paths) {
    auto expansions = pool.make_span_zeroed<CompletionState>(weight.getCompletions());
    std::vector<Edge> found;
    std::vector<Group> groups;
    std::vector<SpellingDocs> present;
    std::vector<std::pair<int64_t, const TypoWeight::Alternative*>> alternatives;
    std::vector<bool> covered(paths.places());
    for (const auto& edge : weight.getEdges()) {
      if (edge.places > 1 && std::ranges::any_of(edge.alternatives, [&](const auto& a) { return a.docFreq(segment) > 0; })) {
        paths.reachBack(edge.places);
      }
    }
    bool byPlace = !paths.joins() && paths.all();
    // A match has every place, so it has the dearest spellings where it has no others.
    bool implied = matched && byPlace && paths.omissible() == 0;
    for (const auto& edge : weight.getEdges()) {
      alternatives.clear();
      for (const auto& a : edge.alternatives) {
        if (a.docFreq(segment) > 0) alternatives.emplace_back(a.cost(finest), &a);
      }
      if (alternatives.empty()) continue;
      std::ranges::stable_sort(alternatives, {}, [](const auto& a) { return a.first; });
      for (int32_t p = edge.first; p < edge.end(); p++) covered[(size_t)p] = true;
      int64_t otherwise = byPlace && paths.mayMiss((size_t)edge.first) && paths.omissible() > 0 ? MISSING : NO_WAY;
      if (implied) {
        otherwise = alternatives.back().first;
        std::erase_if(alternatives, [&](const auto& a) { return a.first == otherwise; });
        if (alternatives.empty()) {
          always += otherwise;
          continue;
        }
      }
      groups.clear();
      for (const auto& [cost, a] : alternatives) {
        if (groups.empty() || groups.back().cost != cost) {
          groups.push_back({.cost = cost, .begin = present.size(), .end = 0, .bits = pool.make<Matches::Bits>()});
        }
        present.emplace_back(*a, segment, expansions);
        groups.back().end = present.size();
      }
      found.push_back({edge.first, edge.places, otherwise, pool.copy_span(std::span(groups))});
    }
    if (byPlace) {
      for (size_t p = 0; p < covered.size(); p++) {
        if (!covered[p]) always = plus(always, paths.mayMiss(p) && paths.omissible() > 0 ? MISSING : NO_WAY);
      }
      if (always >= tooMany()) always = NO_WAY;
    } else {
      cells = pool.make_span<int64_t>(paths.rows * states.count);
    }
    edges = pool.copy_span(std::span(found));
    terms = pool.copy_span(std::span(present));
    next = pool.make_span<int32_t>(terms.size());
    std::ranges::transform(terms, next.begin(), &SpellingDocs::firstUnread);
  }

  void read(std::span<const int32_t> docs, std::span<int64_t> costs) override {
    std::ranges::fill(costs, always);
    if (edges.empty()) {
      if (!cells.empty()) std::ranges::fill(costs, NO_WAY);
      return;
    }
    for (size_t i = 0, end; i < docs.size(); i = end) {
      if (docs[i] >= windowEnd) fillWindow(docs[i], docs.back());
      for (end = i + 1; end < docs.size() && docs[end] < windowEnd;) end++;
      if (!cells.empty()) {
        for (size_t d = i; d < end; d++) costs[d] = cheapestPath(docs[d]);
        continue;
      }
      for (const Edge& edge : edges) {
        for (size_t d = i; d < end; d++) costs[d] = plus(costs[d], costOf(edge, docs[d]));
      }
      for (size_t d = i; d < end; d++) if (costs[d] >= tooMany()) costs[d] = NO_WAY;
    }
  }
};

// Whether documents match another query.
class OtherReader final : public MatchCounts::Reader {
  Query::Scorer* scorer = nullptr;
  bool without;

public:
  OtherReader(MemPool& pool, Query::Weight& weight, IndexReader::Segment& segment, const Query::Demand& demand, bool without)
      : without(without) {
    auto* supplier = weight.scorerSupplier(pool, segment);
    if (supplier) scorer = supplier->resolve(pool, supplier->makePlanContext(demand))->build(pool);
  }

  void read(std::span<const int32_t> docs, std::span<int64_t> costs) override {
    for (size_t i = 0; i < docs.size(); i++) {
      if (scorer && scorer->docId() < docs[i]) scorer->advance(docs[i]);
      bool has = scorer && scorer->docId() == docs[i];
      costs[i] = has != without ? 0 : NO_WAY;
    }
  }
};

// Adds up what the cheapest of its parts cost, or all.
class PartsReader final : public MatchCounts::Reader {
  static constexpr size_t BATCH = 128;

  std::span<MatchCounts::Reader*> parts;
  size_t atLeast;
  std::span<int64_t> costs;  // part by part

public:
  PartsReader(MemPool& pool, std::span<MatchCounts::Reader*> parts, size_t atLeast)
      : parts(parts), atLeast(atLeast), costs(pool.make_span<int64_t>((parts.size() + 1) * BATCH)) {}

  void read(std::span<const int32_t> docs, std::span<int64_t> out) override {
    for (size_t from = 0; from < docs.size(); from += BATCH) {
      auto batch = docs.subspan(from, std::min(BATCH, docs.size() - from));
      for (size_t p = 0; p < parts.size(); p++) parts[p]->read(batch, costs.subspan(p * BATCH, batch.size()));
      auto each = costs.subspan(parts.size() * BATCH, parts.size());
      for (size_t d = 0; d < batch.size(); d++) {
        for (size_t p = 0; p < parts.size(); p++) each[p] = costs[p * BATCH + d];
        if (atLeast < parts.size()) std::ranges::nth_element(each, each.begin() + (ptrdiff_t)atLeast);
        int64_t sum = 0;
        for (int64_t cost : each.first(atLeast)) sum = plus(sum, cost);
        out[from + d] = sum;
      }
    }
  }
};

// The cheapest of the rows under a document.
class RowsReader final : public MatchCounts::Reader {
  static constexpr size_t BATCH = 128;

  MatchCounts::Reader& rows;
  OwnershipMapper::Cursor owners;

public:
  RowsReader(MemPool& pool, MatchCounts::Reader& rows, const OwnershipMapper& mapper) : rows(rows), owners(mapper, pool) {}

  void read(std::span<const int32_t> docs, std::span<int64_t> costs) override {
    std::array<int32_t, BATCH> batch;
    std::array<int64_t, BATCH> found;
    for (size_t i = 0; i < docs.size(); i++) {
      auto family = owners.seek(docs[i]);
      costs[i] = NO_WAY;
      for (int32_t row = family.first; row < family.end;) {
        size_t n = 0;
        while (n < BATCH && row < family.end) batch[n++] = row++;
        rows.read(std::span(batch).first(n), std::span(found).first(n));
        costs[i] = std::min(costs[i], *std::min_element(found.begin(), found.begin() + (ptrdiff_t)n));
      }
    }
  }
};

// Documents that do not match lack all words.
class OptionalReader final : public MatchCounts::Reader {
  MatchCounts::Reader& matching;
  int64_t lacksAll;

public:
  OptionalReader(MatchCounts::Reader& matching, int64_t places) : matching(matching), lacksAll(places * MISSING) {}

  void read(std::span<const int32_t> docs, std::span<int64_t> costs) override {
    matching.read(docs, costs);
    for (auto& cost : costs) if (cost == NO_WAY) cost = lacksAll;
  }
};

class ConstantReader final : public MatchCounts::Reader {
  int64_t cost;

public:
  explicit ConstantReader(int64_t cost) : cost(cost) {}
  void read(std::span<const int32_t>, std::span<int64_t> costs) override { std::ranges::fill(costs, cost); }
};

// A part with its weights. What its reader is asked for may be known to match.
class Part final : public MatchCounts {
  TypedPart::Kind kind;
  bool matched;
  bool lacksAll = false;            // documents that do not match lack all words
  Query::Weight* weight = nullptr;  // of a leaf
  const TypoWeight* words = nullptr;  // the same if it can match
  const ToParentQuery* rows = nullptr;
  std::span<Part*> parts = {};
  size_t atLeast = 0;
  int64_t places = 0;               // that a document has to have
  bool possible = true;             // some document may match
  Ranges between = {};

  Range& range(MatchKey key) { return between[(size_t)key]; }

  void measure() {
    struct Cell { std::array<Range, 2> ranges; bool any; };
    struct Ops {
      Cell edge;

      void begin(Cell& cell, bool any) { cell = {.ranges = {}, .any = any}; }
      static void add(Cell& to, const Cell& from) {
        if (!from.any) return;
        for (size_t k = 0; k < 2; k++) {
          auto& range = to.ranges[k];
          range = to.any ? Range{std::min(range.least, from.ranges[k].least), std::max(range.most, from.ranges[k].most)}
                         : from.ranges[k];
        }
        to.any = true;
      }
      void join(Cell& to, const Cell& from) { add(to, from); }
      bool open(const TypoWeight::Edge& of) {
        edge.any = false;
        for (const auto& a : of.alternatives) add(edge, {{Range{(int64_t)a.typos, (int64_t)a.typos}, Range{(int64_t)a.spacing, (int64_t)a.spacing}}, true});
        return edge.any;
      }
      void take(Cell& to, Cell from) {
        for (size_t k = 0; k < 2; k++) {
          from.ranges[k].least += edge.ranges[k].least;
          from.ranges[k].most += edge.ranges[k].most;
        }
        add(to, from);
      }
    };
    Paths paths(words->getQuery());
    PathStates states(paths);
    for (const auto& edge : words->getEdges()) paths.reachBack(edge.places);
    std::vector<Cell> cells(paths.rows * states.count);
    auto last = followPaths(paths, states, std::span(cells), words->getEdges(), Ops{});
    Cell all{};
    Cell lacking{};
    for (size_t s = states.enough(); s < states.count; s++) {
      Ops::add(all, last[s]);
      int64_t missing = paths.all() ? (int64_t)s : 0;
      if (last[s].any) Ops::add(lacking, {{Range{missing, missing}}, true});
    }
    possible = all.any;
    between = {lacking.ranges[0], all.ranges[0], all.ranges[1]};
    places = (int64_t)paths.required;
  }

  void measureParts() {
    size_t some = (size_t)std::ranges::count(parts, true, &Part::possible);
    possible = some >= atLeast;
    std::vector<int64_t> least, most, lacked;
    for (const Part* part : parts) lacked.push_back(part->places);
    std::ranges::sort(lacked);
    places = std::accumulate(lacked.begin(), lacked.begin() + (ptrdiff_t)atLeast, (int64_t)0);
    if (!possible) return;
    for (size_t k = 0; k < between.size(); k++) {
      least.clear();
      most.clear();
      for (const Part* part : parts) {
        if (!part->possible) continue;
        least.push_back(part->between[k].least);
        most.push_back(part->between[k].most);
      }
      std::ranges::sort(least);
      std::ranges::sort(most, std::greater<>());
      between[k] = {std::accumulate(least.begin(), least.begin() + (ptrdiff_t)atLeast, (int64_t)0),
                    std::accumulate(most.begin(), most.begin() + (ptrdiff_t)atLeast, (int64_t)0)};
    }
  }

public:
  Part(Query::Context& context, const TypedPart& typed, bool matched, size_t& leaf)
      : MatchCounts(context.planningContext().topReader), kind(typed.kind), matched(matched) {
    MemPool& pool = context.pool;
    using Kind = TypedPart::Kind;
    switch (kind) {
      case Kind::WORDS:
      case Kind::OTHER:
      case Kind::WITHOUT:
        // Normalization may have dropped it from the list's query.
        typed.query->validateLogical(context.planningContext());
        weight = context.createRootWeight(*typed.query, 0, {Query::ReadEdge::Role::MATCH_COUNTS, leaf++});
        assert(!weight->needsPrepare());  // nothing that can be typed does
        if (kind != Kind::WORDS) break;
        words = dynamic_cast<const TypoWeight*>(weight);
        if (words) measure();
        else possible = false;
        if (!possible) places = static_cast<const TypoQuery&>(*typed.query).requiredPlaces();
        break;
      case Kind::ROWS: {
        rows = static_cast<const ToParentQuery*>(typed.query);
        auto* source = Query::Context::create(&context.arena(), rows->getSource());
        parts = pool.make_span<Part*>(1);
        parts[0] = pool.make<Part>(*source, typed.parts.front(), false, leaf);
        std::tie(between, possible, places) = std::tie(parts[0]->between, parts[0]->possible, parts[0]->places);
        break;
      }
      case Kind::ALL:
      case Kind::SOME: {
        bool all = kind == Kind::ALL;
        std::vector<Part*> made;
        for (const auto& part : typed.parts) {
          // Nothing is asked of a part that all documents match and that has no words.
          if (all && matched && !part.hasWords()) continue;
          made.push_back(pool.make<Part>(context, part, all && matched && !part.optional, leaf));
        }
        parts = pool.copy_span(std::span(made));
        atLeast = all ? parts.size() : std::min((size_t)typed.atLeast, parts.size());
        measureParts();
        break;
      }
    }
    if (typed.optional) mayLackAll();
  }

  // Instead of not matching.
  void mayLackAll() {
    lacksAll = true;
    places = std::max<int64_t>(places, 1);
    Range& missing = range(MatchKey::MISSING);
    if (!possible) {
      between = {};
      missing = {places, places};
    } else {
      missing = {std::min(missing.least, places), std::max(missing.most, places)};
      for (auto key : {MatchKey::TYPOS, MatchKey::SPACING}) range(key).least = 0;
    }
    possible = true;
  }

  const Ranges& ranges() const override { return between; }

  Reader& matching(MemPool& pool, IndexReader::Segment& segment, MatchKey finest, const Query::Demand& demand) const {
    using Kind = TypedPart::Kind;
    switch (kind) {
      case Kind::WORDS:
        if (!words) return *pool.make<ConstantReader>(NO_WAY);
        return *pool.make<WordsReader>(pool, *words, segment, matched, finest, demand);
      case Kind::OTHER:
      case Kind::WITHOUT:
        return *pool.make<OtherReader>(pool, *weight, segment, demand, kind == Kind::WITHOUT);
      case Kind::ROWS: {
        const auto* mapper = static_cast<const OwnershipRelation&>(rows->getRelation()).mapper((size_t)segment.ord);
        if (!mapper) return *pool.make<ConstantReader>(NO_WAY);
        auto& source = rows->getSource().topReader.segments()[(size_t)segment.ord];
        return *pool.make<RowsReader>(pool, parts[0]->reader(pool, source, finest, {}), *mapper);
      }
      case Kind::ALL:
      case Kind::SOME:
        break;
    }
    if (parts.empty()) return *pool.make<ConstantReader>(0);
    auto readers = pool.make_span<Reader*>(parts.size());
    std::ranges::transform(parts, readers.begin(), [&](const Part* part) { return &part->reader(pool, segment, finest, demand); });
    return readers.size() == 1 ? *readers[0] : *pool.make<PartsReader>(pool, readers, atLeast);
  }

  Reader& reader(MemPool& pool, IndexReader::Segment& segment, MatchKey finest, const Query::Demand& demand) const override {
    auto& reader = matching(pool, segment, finest, demand);
    return lacksAll ? *pool.make<OptionalReader>(reader, places) : reader;
  }
};

} // namespace match_counts
