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
// over the places of what one occurrence gives in the same field. All in bytes, rounded
// up. What a document needs with its factor to reach the floor is a byte for each code,
// rounded down.
class TextCeilings {
  static constexpr size_t CODES = 256;
  static constexpr double UNITS = 250.0;  // steps of what one occurrence at each place gives
  static constexpr uint8_t IMPOSSIBLE = 255;  // more than any document has
  // Factors can be so small that scores are next to zero, where floats are this far apart
  // and each product is rounded by up to that much.
  static constexpr double STEP = std::numeric_limits<float>::denorm_min();
  using Table = ByteTable;
  struct alignas(64) Bytes : std::array<uint8_t, 64> {};
  using Prices256 = std::array<float, CODES>;

  // Terms of a field that the same readings allow, by what they need.
  struct Class {
    const Matches::Group* group;
    int32_t place;
    int32_t places;
    int32_t field;
    bool literal = false;                 // all of its documents have the word as typed
    bool wholeLiteral = false;            // those with the whole word do
    DocsOnlyEnum* whole = nullptr;        // the documents with the whole word among completions
    Matches::Bits* wholeDocs = nullptr;
    const Matches::Bits* bits = nullptr;  // of the window
    Table text;
    Table wholeText;
    Table unit;
  };

  struct Field {
    const uint8_t* flat = nullptr;
    const NormsReader* packed = nullptr;
    int64_t round = 0;  // the last one that asked for its lengths
    // Closeness by the sum of what one occurrence gives at each place.
    Table start;
    Table whole;
    // Closeness needs a run, and here all places are in the same one.
    bool together = false;
    bool used = false;
  };

  // What is known of 64 documents, whichever they are.
  struct Word {
    uint64_t docs;                                          // that are asked for
    ByteBlock factor;                                       // codes of `highest`, if there are factors
    std::span<ByteBlock> lengths;                           // by field, if it has one of the classes
    std::span<uint64_t> here, whole;                        // by class of the window: who has it, and who has the word whole
    std::array<uint64_t, TypoQuery::MAX_OMISSIONS> lacking;  // so many places
  };

  // Documents of several words side by side. A factor leaves few of a word, and there may be
  // few matches to begin with, while 64 are asked for the price of one.
  struct Packed {
    // Up to so many of a word: if there are more, two such words do not fit together. To
    // move that many one after another, as on AVX2 and NEON, costs more than it saves.
    static constexpr int32_t MOST = GATHERS_BYTES_AT_ONCE ? 32 : 12;
    using Row = std::array<uint8_t, 2 * 64>;  // up to 64 are written behind those that are there
    struct Part {
      size_t word;
      int32_t first;  // document of it
      int32_t at;
      uint64_t docs;
    };

    int32_t size = 0;   // in documents
    size_t count = 0;   // of the words that they are from
    std::array<Part, 64> parts;
    Row factor;
    Word word = {};
  };

  MemPool& pool;
  int32_t maxDoc;
  size_t places;
  std::span<Class> classes;  // by place, and there by field
  std::span<const Class*> found;  // those that the window has
  size_t count = 0;               // of them
  std::span<Field> fields;
  int64_t round = 0;              // documents are asked for in rounds of up to 64
  Word word = {};
  Packed packed;
  std::span<uint64_t> present;  // by place and field, of the word
  std::span<uint64_t> literal;
  std::span<ByteBlock> units;   // by field
  // Of the fields of a place the best one counts, and the others by the tie.
  float tie;
  Table best;
  Table others;
  double scale = 0.0;
  std::span<const float> omissions;  // the factors of documents that lack places
  ScoreFloorProvider* factors;  // of the parent, or null if the floor is one of the text
  std::span<const ScoreFloorProvider::Coded> coded;
  const bool close;             // whether closeness can give something
  std::span<Table> deficits;    // of several factors, to add up
  std::array<double, CODES> highest;  // of the factor by its code, or by the sum of the deficits
  float floor = 0.0f;
  std::span<Table> needs;       // by the places that are lacked
  std::array<uint8_t, 1 + TypoQuery::MAX_OMISSIONS> reach;  // the most that such a document can have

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
    double lane = 0.0;  // they all have the same
    for (const auto& l : prices.lanes) if (to.group->alternatives[0]->from <= l.reading) lane = std::max(lane, (double)l.factor);
    bool severalWhole = false;
    // Terms of the same weight differ by how often a document of up to some length has them at most.
    using Frequencies = std::array<int32_t, CODES>;
    struct Alike {
      const TypoWeight::Alternative* a;
      const Similarity::BM25Scorer* bm25;
      Frequencies tf;

      void raise(int32_t norm, int32_t past, int32_t most) {
        for (auto& frequency : std::span(tf).subspan((size_t)norm, (size_t)(past - norm))) frequency = std::max(frequency, most);
      }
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
      auto state = [&](const CachedTermInfo& term) -> const TermsEnum::PostingsState& { return *term.docsState((size_t)segment.ord); };
      if (!norms) {
        same->tf.fill(INT32_MAX);
      } else if (!a->phrase) {
        int32_t last = 0, most = 0;
        JointTerm(state(*a->info), *norms, maxDoc).visitSegment([&](int32_t tf, int32_t norm) {
          same->raise(last, norm, most);
          last = norm;
          most = tf;
        });
        same->raise(last, CODES, most);
      } else {
        JointTerm first(state(*a->halves[0]), *norms, maxDoc), second(state(*a->halves[1]), *norms, maxDoc);
        const auto& one = first.at(true, 0).tf;
        const auto& other = second.at(true, 0).tf;
        for (size_t n = 0; n < CODES; n++) same->tf[n] = std::max(same->tf[n], std::min(one[n], other[n]));
      }
    }
    Frequencies once;
    once.fill(1);
    for (auto& [a, bm25, tf] : alike) {
      Prices256 price, one;
      bm25->scoreCodes(tf, price);
      bm25->scoreCodes(once, one);
      double weight = lane * a->weight;
      raise(text, price, weight * a->textPrice(1.0f));
      if (a->completion) raise(wholeText, price, weight * a->textPrice(1.0f, true));
      if (closeness > 0.0) raise(unit, one, weight * closeness);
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
      : pool(pool), maxDoc(segment.maxDoc()), places(prices.paths.places()),
        fields(pool.make_span<Field>(weight.getQuery().getTyped().fields.size())), tie(prices.tie),
        omissions(weight.getFactors().omissions), factors(factors),
        coded(factors ? factors->ceilings() : std::span<const ScoreFloorProvider::Coded>{}), close(positions != nullptr) {
    std::vector<std::pair<size_t, Class>> from;  // with its edge
    matches.forGroups([&](size_t edge, int32_t first, int32_t count, const Matches::Group& group) {
      Class to{};
      to.group = &group;
      to.place = first;
      to.places = count;
      to.field = group.alternatives[0]->field;
      from.push_back({edge, to});
    });
    std::ranges::stable_sort(from, {}, [](const auto& f) { return std::pair(f.second.place, f.second.field); });
    classes = pool.make_span<Class>(from.size());
    found = pool.make_span<const Class*>(classes.size());
    present = pool.make_span<uint64_t>(places * fields.size());
    literal = pool.make_span<uint64_t>(places * fields.size());
    units = pool.make_span<ByteBlock>(fields.size());
    for (Word* to : {&word, &packed.word}) {
      to->lengths = pool.make_span<ByteBlock>(fields.size());
      to->here = pool.make_span<uint64_t>(classes.size());
      to->whole = pool.make_span<uint64_t>(classes.size());
    }

    struct Made { Prices256 text, wholeText, unit; };
    std::vector<Made> made(from.size());
    std::vector<float> texts(places * fields.size()), once(places * fields.size());
    for (size_t c = 0; c < from.size(); c++) {
      classes[c] = from[c].second;
      auto& to = made[c];
      makeClass(classes[c], to.text, to.wholeText, to.unit, prices, positions, weight, segment, from[c].first);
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
      classes[c].text = up(made[c].text, margin * scale);
      classes[c].wholeText = up(made[c].wholeText, margin * scale);
      classes[c].unit = up(made[c].unit, unitScale);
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

  // Of 64 documents from this one on, what a column has for them.
  ByteBlock codes(const uint8_t* byDoc, int32_t first) const {
    if (first + 64 <= maxDoc) return ByteBlock::load(byDoc + first);
    Bytes last{};
    std::copy(byDoc + first, byDoc + maxDoc, last.begin());
    return ByteBlock::load(last.data());
  }

  // Their lengths, or 0, which stands for all, where those are not known.
  ByteBlock lengths(const Field& field, int32_t first) const {
    if (field.flat) return codes(field.flat, first);
    if (!field.packed) return ByteBlock::fill(0);
    std::array<int32_t, 64> docs;
    Bytes unpacked;
    int32_t count = std::min(64, maxDoc - first);
    std::iota(docs.begin(), docs.begin() + count, first);
    field.packed->byDocValues(docs.data(), count, unpacked.data());
    return ByteBlock::load(unpacked.data());
  }

  // Where closeness is possible at all in a field, and where all has been typed.
  std::pair<uint64_t, uint64_t> together(size_t f) const {
    uint64_t once = 0, twice = 0, whole = ~0ull;
    for (size_t p = 0; p < places; p++) {
      uint64_t here = present[p * fields.size() + f];
      twice |= once & here;
      once |= here;
      whole &= literal[p * fields.size() + f];
    }
    uint64_t any = fields[f].together ? twice : once;
    return {any, any & whole};
  }

  // Of a word those that can reach the floor by their factors, whose codes of `highest` it
  // gives, with the most that a document has that lacks as many places.
  uint64_t keepByFactor(uint64_t docs, size_t w, int32_t first, std::span<const Matches::Bits> lacking,
                        ByteBlock& to) const {
    to = codes(coded[0].byDoc, first);
    if (coded.size() > 1) {
      to = ByteBlock::look(deficits[0], to, docs);
      for (size_t i = 1; i < coded.size(); i++) {
        to = add(to, ByteBlock::look(deficits[i], codes(coded[i].byDoc, first), docs));
      }
    }
    uint64_t drops = 0, complete = docs;
    for (size_t k = lacking.size() + 1; k-- > 0;) {
      uint64_t of = k == 0 ? complete : lacking[k - 1][w] & docs;
      if (of == 0) continue;
      complete &= ~of;
      drops |= of & atLeast(ByteBlock::look(needs[k], to, of), ByteBlock::fill((uint8_t)(reach[k] + 1)));
    }
    return docs & ~drops;
  }

  // Of a word of the window.
  void gather(size_t w, int32_t first, std::span<const Matches::Bits> lacking) {
    round++;
    for (size_t c = 0; c < count; c++) {
      const Class& from = *found[c];
      uint64_t here = word.here[c] = (*from.bits)[w] & word.docs;
      word.whole[c] = here && from.whole ? here & (*from.wholeDocs)[w] : 0;
      Field& field = fields[(size_t)from.field];
      if (here == 0 || field.round == round) continue;
      word.lengths[(size_t)from.field] = lengths(field, first);
      field.round = round;
    }
    for (size_t k = 0; k < lacking.size(); k++) word.lacking[k] = lacking[k][w] & word.docs;
  }

  // Those that can reach the floor by what they have of the text, and their factors.
  uint64_t keepWord(const Word& word, size_t omitted) {
    uint64_t lacks = 0;
    for (size_t k = 0; k < omitted; k++) lacks |= word.lacking[k];
    const uint64_t complete = word.docs & ~lacks;
    // Closeness counts for documents with all places.
    const bool close = this->close && complete != 0;
    if (close) {
      std::ranges::fill(present, 0);
      std::ranges::fill(literal, 0);
      std::ranges::fill(units, ByteBlock::fill(0));
    }
    auto sum = ByteBlock::fill(0);
    for (size_t c = 0; c < count;) {
      int32_t place = found[c]->place;
      auto highest = ByteBlock::fill(0), all = ByteBlock::fill(0);
      while (c < count && found[c]->place == place) {
        auto f = (size_t)found[c]->field;
        auto text = ByteBlock::fill(0), unit = ByteBlock::fill(0);
        bool any = false;
        for (; c < count && found[c]->place == place && (size_t)found[c]->field == f; c++) {
          const Class& from = *found[c];
          uint64_t here = word.here[c], whole = word.whole[c];
          if (here == 0) continue;
          any = true;
          text = most(text, ByteBlock::look(from.text, word.lengths[f], here));
          if (whole) text = most(text, ByteBlock::look(from.wholeText, word.lengths[f], whole));
          if (!close) continue;
          unit = most(unit, ByteBlock::look(from.unit, word.lengths[f], here));
          uint64_t typed = from.literal ? here : from.wholeLiteral ? whole : 0;
          for (int32_t p = place; p < place + from.places; p++) {
            present[(size_t)p * fields.size() + f] |= here;
            literal[(size_t)p * fields.size() + f] |= typed;
          }
        }
        if (!any) continue;
        highest = most(highest, text);
        if (tie > 0.0f) all = add(all, tie < 1.0f ? ByteBlock::look(others, text, word.docs) : text);
        if (close) units[f] = add(units[f], unit);
      }
      if (tie == 0.0f) sum = add(sum, highest);
      else sum = add(sum, tie < 1.0f ? add(all, ByteBlock::look(best, highest, word.docs)) : all);
    }
    auto extra = ByteBlock::fill(0);
    for (size_t f = 0; close && f < fields.size(); f++) {
      auto [any, whole] = together(f);
      if (any == 0) continue;
      extra = most(extra, ByteBlock::look(fields[f].start, units[f], any));
      if (whole) extra = most(extra, ByteBlock::look(fields[f].whole, units[f], whole));
    }
    // What lacks some places needs more of the others.
    uint64_t kept = 0;
    for (size_t k = 0; k <= omitted; k++) {
      uint64_t of = k == 0 ? complete : word.lacking[k - 1];
      if (of == 0) continue;
      auto need = coded.empty() ? ByteBlock::fill(needs[k][0]) : ByteBlock::look(needs[k], word.factor, of);
      kept |= of & atLeast(k == 0 ? add(sum, extra) : sum, need);
    }
    return kept;
  }

  // Adds those of a word of the window.
  void pack(size_t w, uint64_t docs, int32_t first) {
    if (!coded.empty()) gatherBytes((const uint8_t*)&word.factor, docs, packed.factor.data() + packed.size);
    packed.parts[packed.count++] = {w, first, packed.size, docs};
    packed.size += std::popcount(docs);
  }

  // What some words of the window have for those that are packed.
  static uint64_t extract(const Matches::Bits& bits, std::span<const Packed::Part> parts) {
    uint64_t out = 0;
    for (const auto& part : parts) out |= screaming::BitSet::extractBits(bits[part.word], part.docs) << part.at;
    return out;
  }

  ByteBlock lengths(const Field& field, std::span<const Packed::Part> parts) const {
    if (!field.flat && !field.packed) return ByteBlock::fill(0);
    Packed::Row row;
    if (field.flat) {
      for (const auto& part : parts) gatherBytes(field.flat + part.first, part.docs, row.data() + part.at);
    } else {
      std::array<int32_t, 64> docs;
      size_t count = 0;
      for (const auto& part : parts) {
        for (uint64_t rest = part.docs; rest; rest &= rest - 1) docs[count++] = part.first + std::countr_zero(rest);
      }
      field.packed->byDocValues(docs.data(), (int32_t)count, row.data());
    }
    return ByteBlock::load(row.data());
  }

  // Asks for those that are packed, and tells the words that they are from.
  void keepPacked(std::span<uint64_t> bits, std::span<const Matches::Bits> lacking) {
    if (packed.size == 0) return;
    const auto parts = std::span<const Packed::Part>(packed.parts).first(packed.count);
    Word& all = packed.word;
    all.docs = packed.size == 64 ? ~0ull : (1ull << packed.size) - 1;
    if (!coded.empty()) all.factor = ByteBlock::load(packed.factor.data());
    round++;
    for (size_t c = 0; c < count; c++) {
      const Class& from = *found[c];
      all.here[c] = extract(*from.bits, parts);
      all.whole[c] = all.here[c] && from.whole ? all.here[c] & extract(*from.wholeDocs, parts) : 0;
      Field& field = fields[(size_t)from.field];
      if (all.here[c] == 0 || field.round == round) continue;
      all.lengths[(size_t)from.field] = lengths(field, parts);
      field.round = round;
    }
    for (size_t k = 0; k < lacking.size(); k++) all.lacking[k] = extract(lacking[k], parts);
    uint64_t kept = keepWord(all, lacking.size());
    for (const auto& part : parts) bits[part.word] = screaming::BitSet::depositBits(kept >> part.at, part.docs);
    packed.size = 0;
    packed.count = 0;
  }

  // Which ones have the whole word among completions. If they are few, each is looked up,
  // as the list of a short word is long.
  void findWhole(const Class& from, std::span<const uint64_t> bits, int32_t start, int32_t end) const {
    constexpr int64_t LOOKUP = 32;  // documents of the list that are read in the same time
    DocsOnlyEnum& docs = *from.whole;
    std::fill_n(from.wholeDocs->begin(), bits.size(), 0);
    int64_t many = 0;
    for (size_t w = 0; w < bits.size(); w++) many += std::popcount(bits[w] & (*from.bits)[w]);
    if (many * LOOKUP * maxDoc >= (int64_t)docs.numDocs() * (end - start)) {
      if (docs.docId() < start) docs.advance(start);
      if (docs.docId() < end) docs.intoBitSet(*from.wholeDocs, start, end);
      return;
    }
    for (size_t w = 0; w < bits.size(); w++) {
      for (uint64_t rest = bits[w] & (*from.bits)[w]; rest; rest &= rest - 1) {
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
      from.bits = matches.bitsOf(*from.group);
      if (!from.bits) continue;
      found[count++] = &from;
      if (from.whole) findWhole(from, bits, start, end);
    }
    uint64_t byFactor = 0;
    for (size_t w = 0; w < bits.size(); w++) {
      if (bits[w] == 0) continue;
      int32_t first = start + (int32_t)(w * 64);
      word.docs = coded.empty() ? bits[w] : keepByFactor(bits[w], w, first, lacking, word.factor);
      byFactor += (uint64_t)std::popcount(bits[w] & ~word.docs);
      bits[w] = 0;
      const int32_t many = std::popcount(word.docs);
      if (many == 0) continue;
      if (many > Packed::MOST) {
        gather(w, first, lacking);
        bits[w] = keepWord(word, lacking.size());
        continue;
      }
      if (packed.size + many > 64) keepPacked(bits, lacking);
      pack(w, word.docs, first);
    }
    keepPacked(bits, lacking);
    if (SkipStats::enabled) SkipStats::typoFactorCuts += (int64_t)byFactor;
  }
};
