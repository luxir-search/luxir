// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The most that the documents of a window can score, from what is in memory:
// the masks of its terms, the lengths of its fields, and the codes that bound
// the factor of a parent, if it has one. No posting is opened for its price, and
// no column.
//
// The text of a document is at most the sum over the places of the best that
// one of its terms gives there at that length in each field. A join counts at its
// first place, and the edges of a path begin at different ones, so no path has more.
// Closeness, which counts for documents with all places, is at most a share of the sum
// over the places of what one occurrence gives in the same field. A document with all
// places is read in one way: if one of them has only a correction, the words at the others
// count as little. All in bytes, rounded up. What a document needs with its factor to reach
// the floor is a byte for each code, rounded down.
class TextCeilings : ceilings::State {
  static constexpr size_t CODES = 256;
  static constexpr double UNITS = 250.0;  // steps of what one occurrence at each place gives
  static constexpr uint8_t IMPOSSIBLE = 255;  // more than any document has
  // Factors can be so small that scores are next to zero, where floats are this far apart
  // and each product is rounded by up to that much.
  static constexpr double STEP = std::numeric_limits<float>::denorm_min();
  using Table = ByteTable;
  using Prices256 = std::array<float, CODES>;

  struct Class : ceilings::Class {
    const Matches::Group* group;
    DocsOnlyEnum* whole = nullptr;       // the documents with the whole word among completions
    Matches::Bits* wholeDocs = nullptr;  // of the window
  };
  using Field = ceilings::Field;

  MemPool& pool;
  std::span<Class> classes;  // by place, and there by field
  double scale = 0.0;
  std::array<double, ceilings::READINGS> read{};  // the highest factor of each reading and the freer ones
  std::span<const float> omissions;  // the factors of documents that lack places
  ScoreFloorProvider* factors;  // of the parent, or null if the floor is one of the text
  std::array<double, CODES> highest;  // of the factor by its code, or by the sum of the deficits
  float floor = 0.0f;
  const ceilings::KeepFn keepIn = ceilings::supported().back().keep;

  // The most for what is no number, too. A loop of these becomes vector code, which one of
  // std::ceil does not.
  static uint8_t up(double value) {
    double most = std::min(255.0, value);
    int32_t down = (int32_t)most;
    return (uint8_t)(down + ((double)down < most));
  }

  // Prices in steps. They are written to a table of its own, as bytes may alias anything.
  static Table up(const Prices256& prices, double scale) {
    Table out;
    for (size_t n = 0; n < CODES; n++) out[n] = up((double)prices[n] * scale);
    return out;
  }

  // Raises each to a factor times a price, at least to the least float that is as precise
  // as others, unless it is zero.
  static void raise(Prices256& to, const Prices256& prices, double factor) {
    for (size_t n = 0; n < CODES; n++) {
      double price = factor * (double)prices[n];
      float least = price > 0.0 ? std::numeric_limits<float>::min() : 0.0f;
      to[n] = std::max(to[n], std::max((float)price, least));
    }
  }

  static float highestOf(const Prices256& prices) {
    std::array<float, 16> most{};
    for (size_t n = 0; n < CODES; n += most.size()) {
      for (size_t i = 0; i < most.size(); i++) most[i] = std::max(most[i], prices[n + i]);
    }
    return *std::ranges::max_element(most);
  }

  void makeClass(Class& to, Prices256& text, Prices256& wholeText, Prices256& unit,
                 const Prices& prices, const ProximityPrices* positions, const TypoWeight& weight,
                 IndexReader::Segment& segment, size_t edge) {
    const auto& from = weight.getEdges()[edge];
    text.fill(0.0f);
    wholeText.fill(0.0f);
    unit.fill(0.0f);
    Field& field = fields[(size_t)to.field];
    double closeness = positions ? (double)positions->plan.weight * positions->fields[(size_t)to.field].factor : 0.0;
    to.reading = (uint8_t)to.group->alternatives[0]->from;  // they all have the same
    const double lane = read[to.reading];
    bool severalWhole = false;
    // Terms of the same weight differ by how often a document of up to some length has them at most.
    using Frequencies = std::array<int32_t, CODES>;
    struct Alike {
      const TypoWeight::Alternative* a;
      const Similarity::BM25Scorer* bm25;
      Frequencies tf;
    };
    std::vector<Alike> alike;
    for (const auto* a : to.group->alternatives) {
      auto [norms, bm25] = a->bm25.at(pool, segment, weight.getField(a->field));
      if (norms && !field.used) {
        if (norms->isFlat()) field.flat = norms->flatBase();
        else if (norms->isByDoc() || norms->isConstant()) field.packed = norms;
      }
      field.used = true;
      if (positions) {
        const auto& label = positions->plan.edges[edge].alternatives[(size_t)(a - from.alternatives.data())].label;
        const bool pair = a->completion && !a->completion->pairUpper.empty();
        to.literal |= label.literal && (!a->completion || pair);
        to.wholeLiteral |= label.literal;
      }
      auto same = std::ranges::find_if(alike, [&](const Alike& other) {
        return other.bm25 == bm25 && other.a->weight == a->weight && other.a->wholeBoost == a->wholeBoost
            && !other.a->completion == !a->completion;
      });
      if (same == alike.end()) {
        same = alike.insert(same, {a, bm25, {}});
        same->tf.fill(a->completion ? 1 : 0);
      }
      if (a->completion) {
        if (a->wholeCount(segment.ord) == 0) continue;
        severalWhole |= to.whole != nullptr;
        if (to.whole) continue;
        to.whole = pool.make<DocsOnlyEnum>(*a->info->docsState((size_t)segment.ord));
        to.wholeDocs = pool.make<Matches::Bits>();
        continue;
      }
      if (!norms) {
        same->tf.fill(INT32_MAX);
        continue;
      }
      // Of a phrase its halves are known, and it is not there more often than any of them.
      Frequencies tf;
      tf.fill(INT32_MAX);
      for (const auto* term : a->phrase ? std::span(a->halves) : std::span(&a->info, 1)) {
        JointTerm joint(*term->docsState((size_t)segment.ord), *norms, maxDoc);
        const auto& most = joint.at(true, 0).tf;
        for (size_t n = 0; n < CODES; n++) tf[n] = std::min(tf[n], most[n]);
      }
      for (size_t n = 0; n < CODES; n++) same->tf[n] = std::max(same->tf[n], tf[n]);
    }
    Frequencies once;
    once.fill(1);
    for (auto& [a, bm25, tf] : alike) {
      // A document has a float of the weighted price, too, and what enlarges it enlarges
      // its rounding.
      auto weighted = [&](const Frequencies& frequencies) {
        Prices256 price, out{};
        bm25->scoreCodes(frequencies, price);
        raise(out, price, a->weight);
        return out;
      };
      const Prices256 price = weighted(tf);
      raise(text, price, lane * a->textPrice(1.0f));
      if (a->completion) raise(wholeText, price, lane * a->textPrice(1.0f, true));
      if (closeness > 0.0) raise(unit, weighted(once), lane * closeness);
    }
    // Of one word it is known who has it whole. With several, anyone may.
    if (severalWhole) {
      to.whole = nullptr;
      to.literal |= to.wholeLiteral;
      raise(text, wholeText, 1.0);
    }
    // No document has a length of 0 where lengths are known. It stands for all.
    bool known = field.flat || field.packed;
    for (auto* prices : {&text, &wholeText, &unit}) {
      if (known) (*prices)[0] = 0.0f;
      (*prices)[0] = highestOf(*prices);
    }
  }

public:
  // Positions are given if closeness counts.
  TextCeilings(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const Prices& prices,
               const ProximityPrices* positions, const Matches& matches, ScoreFloorProvider* factors)
      : pool(pool), omissions(weight.getFactors().omissions), factors(factors) {
    maxDoc = segment.maxDoc();
    places = prices.paths.places();
    fields = pool.make_span<Field>(weight.getQuery().getTyped().fields.size());
    tie = prices.tie;
    close = positions != nullptr;
    if (factors) coded = factors->ceilings();
    for (const auto& lane : prices.lanes) {
      for (size_t r = 0; r <= (size_t)lane.reading; r++) read[r] = std::max(read[r], (double)lane.factor);
    }
    byReading = places > 1 && prices.paths.all() && read.back() < read.front();
    struct Begin {
      const Matches::Group* group;
      size_t edge;
      int32_t place, places, field;
    };
    std::vector<Begin> from;
    matches.forGroups([&](size_t edge, int32_t first, int32_t count, const Matches::Group& group) {
      from.push_back({&group, edge, first, count, group.alternatives[0]->field});
    });
    std::ranges::stable_sort(from, {}, [](const Begin& f) { return std::pair(f.place, f.field); });
    classes = pool.make_span<Class>(from.size());
    found = pool.make_span<const ceilings::Class*>(classes.size());
    present = pool.make_span<uint64_t>(places * fields.size());
    literal = pool.make_span<uint64_t>(places * fields.size());
    units = pool.make_span<ceilings::Bytes>(fields.size());
    for (auto* to : {&word, &side}) {
      to->lengths = pool.make_span<ceilings::Bytes>(fields.size());
      to->here = pool.make_span<uint64_t>(classes.size());
      to->whole = pool.make_span<uint64_t>(classes.size());
    }

    struct Made { Prices256 text, wholeText, unit; };
    std::vector<Made> made(from.size());
    std::vector<float> texts(places * fields.size()), once(places * fields.size());
    for (size_t c = 0; c < from.size(); c++) {
      classes[c].group = from[c].group;
      classes[c].place = from[c].place;
      classes[c].places = from[c].places;
      classes[c].field = from[c].field;
      auto& to = made[c];
      makeClass(classes[c], to.text, to.wholeText, to.unit, prices, positions, weight, segment, from[c].edge);
      size_t at = (size_t)classes[c].place * fields.size() + (size_t)classes[c].field;
      texts[at] = std::max({texts[at], to.text[0], to.wholeText[0]});
      once[at] = std::max(once[at], to.unit[0]);
    }

    double total = 0.0;
    std::vector<double> byPlace(places);
    for (size_t p = 0; p < places; p++) {
      double most = 0.0, sum = 0.0;
      for (size_t f = 0; f < fields.size(); f++) {
        double text = texts[p * fields.size() + f];
        most = std::max(most, text);
        sum += text;
      }
      total += byPlace[p] = (1.0 - tie) * most + tie * sum;
    }
    const bool many = places > 1;
    double closest = 0.0;
    std::vector<double> unitTotals(fields.size());
    auto share = [&](size_t f, bool whole) {
      const auto& shares = positions->fields[f].shares.forRun(many);
      float share = whole ? std::max(shares.start, shares.whole) : shares.start;
      return (double)(many ? std::max(1.0f, share) : share);
    };
    for (size_t f = 0; close && f < fields.size(); f++) {
      for (size_t p = 0; p < places; p++) unitTotals[f] += once[p * fields.size() + f];
      closest = std::max(closest, unitTotals[f] * share(f, true));
    }
    const double margin = 1.0 + 1e-5 + 1e-7 * (double)(places * fields.size());
    total = (total + closest) * margin;
    scale = total > 0.0 ? (IMPOSSIBLE - 1) / total : 0.0;
    for (size_t c = 0; c < classes.size(); c++) {
      double unitScale = UNITS / std::max(unitTotals[(size_t)classes[c].field], (double)std::numeric_limits<float>::min());
      Class& to = classes[c];
      for (size_t r = to.reading; r < (byReading ? ceilings::READINGS : to.reading + (size_t)1); r++) {
        const double less = read[r] < read[to.reading] ? read[r] / read[to.reading] : 1.0;
        to.text[r] = up(made[c].text, margin * scale * less);
        if (to.whole) to.wholeText[r] = up(made[c].wholeText, margin * scale * less);
        if (close) to.unit[r] = up(made[c].unit, unitScale * less);
      }
    }
    Prices256 steps;
    std::iota(steps.begin(), steps.end(), 0.0f);
    best = up(steps, 1.0 - tie);
    others = up(steps, tie);
    for (size_t f = 0; close && f < fields.size(); f++) {
      const auto& plan = positions->plan;
      int32_t run = plan.edges.empty() ? -1 : plan.edges.front().geometry[f].run;
      fields[f].together = many && run >= 0 && std::ranges::all_of(plan.edges, [&](const ProximityPlan::Edge& edge) {
        return edge.geometry[f].run == run;
      });
      Prices256 units;
      for (size_t s = 0; s < CODES; s++) units[s] = (float)std::min(s, (size_t)UNITS);
      double unit = unitTotals[f] / UNITS * margin * scale;
      // Of several runs, any may be whole.
      fields[f].start = up(units, unit * share(f, many && !fields[f].together));
      fields[f].whole = up(units, unit * share(f, true));
    }
    needs = pool.make_span<Table>(1 + TypoQuery::MAX_OMISSIONS);
    // Of a document that lacks places nothing begins at as many or more of them, and
    // closeness does not count for it.
    std::ranges::sort(byPlace, std::ranges::greater());
    for (size_t k = 0; k < reach.size(); k++) {
      double most = std::accumulate(byPlace.begin(), byPlace.end() - (ptrdiff_t)std::min(k, places), k == 0 ? closest : 0.0);
      reach[k] = std::min(up(most * margin * scale), (uint8_t)(IMPOSSIBLE - 1));
    }
    prepareFactors();
  }

private:
  // One factor is looked up by its code. For several, how far each is below its
  // highest is added up in steps, and the sum is the code.
  void prepareFactors() {
    highest.fill(1.0);
    if (coded.empty()) return;
    if (coded.size() == 1) {
      std::ranges::copy(coded[0].highest, highest.begin());
      return;
    }
    // Of a factor that goes far down only the upper part needs the steps. What is
    // below them counts as if it were there.
    constexpr double OCTAVES = 8.0;
    double range = 0.0, top = 1.0;
    std::vector<double> tops;
    for (const auto& factor : coded) {
      double hi = *std::ranges::max_element(factor.highest), lo = hi;
      for (float value : factor.highest) if (value > 0.0f) lo = std::min(lo, (double)value);
      tops.push_back(hi);
      top *= hi;
      if (hi > 0.0) range += std::log2(hi / lo);
    }
    double steps = 254.0 / std::clamp(range, 1e-6, OCTAVES);
    deficits = pool.make_span<Table>(coded.size());
    for (size_t i = 0; i < coded.size(); i++) {
      for (size_t c = 0; c < CODES; c++) {
        double value = coded[i].highest[c];
        deficits[i][c] = value > 0.0 ? (uint8_t)std::min(255.0, std::floor(steps * std::log2(tops[i] / value))) : 255;
      }
    }
    for (size_t s = 0; s < CODES; s++) highest[s] = top * std::exp2(-(double)s / steps) * (1.0 + 1e-6);
  }

  void setFloor(float to) {
    if (to == floor) return;
    floor = to;
    const double most = (double)floor - STEP;
    for (size_t k = 0; k < needs.size(); k++) {
      const double by = scale / omissions[k];
      Table need = needs[k];
      for (size_t c = 0; c < (coded.empty() ? 1 : CODES); c++) {
        need[c] = (uint8_t)(int32_t)std::min(255.0, std::max(0.0, (most / highest[c] - STEP) * by));
      }
      needs[k] = need;
    }
  }

  // Which ones have the whole word among completions. If they are few, each is looked up,
  // as the list of a short word is long. That reads a block for each at most, and one to get
  // to the window is read in any case.
  void findWhole(const Class& from, std::span<const uint64_t> bits, int32_t start, int32_t end) const {
    DocsOnlyEnum& docs = *from.whole;
    std::fill_n(from.wholeDocs->begin(), bits.size(), 0);
    int64_t many = 0;
    for (size_t w = 0; w < bits.size(); w++) many += std::popcount(bits[w] & from.bits[w]);
    if ((many - 1) * Postings::DOCS_BLOCK_SIZE * maxDoc >= (int64_t)docs.numDocs() * (end - start)) {
      if (docs.docId() < start) docs.advance(start);
      if (docs.docId() < end) docs.intoBitSet(*from.wholeDocs, start, end);
      return;
    }
    for (size_t w = 0; w < bits.size(); w++) {
      for (uint64_t rest = bits[w] & from.bits[w]; rest; rest &= rest - 1) {
        int32_t doc = start + (int32_t)(w * 64) + std::countr_zero(rest);
        if (docs.docId() < doc) docs.advance(doc);
        if (docs.docId() == doc) (*from.wholeDocs)[w] |= rest & (0 - rest);
      }
    }
  }

public:
  // Drops the documents of a window that cannot reach the floor: that of the parent, or
  // this one. lacking tells which ones lack so many places.
  void keep(std::span<uint64_t> bits, int32_t start, int32_t end, const Matches& matches,
            std::span<const Matches::Bits> lacking, float own) {
    float to = factors ? factors->floor() : own;
    if (!(to > 0.0f)) return;
    setFloor(to);
    count = 0;
    for (Class& from : classes) {
      const Matches::Bits* its = matches.bitsOf(*from.group);
      if (!its) continue;
      from.bits = its->data();
      found[count++] = &from;
      if (!from.whole) continue;
      findWhole(from, bits, start, end);
      from.wholeBits = from.wholeDocs->data();
    }
    omitted = lacking.size();
    for (size_t k = 0; k < omitted; k++) State::lacking[k] = lacking[k].data();
    uint64_t byFactor = keepIn(*this, bits, start);
    if (SkipStats::enabled) SkipStats::typoFactorCuts += (int64_t)byFactor;
  }
};
