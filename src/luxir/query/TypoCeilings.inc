// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The most that the documents of a window can score, from what is in memory:
// the masks of its terms, the lengths of its fields, and the codes that bound
// the factor of a parent. No posting is opened for its price, and no column.
//
// The text of a document is at most the sum over the places of the best that
// one of its terms gives there at that length. A join counts at its first
// place, and the edges of a path begin at different ones, so no path has more.
// Closeness is at most a share of the sum over the places of what one
// occurrence gives in the same field. All in bytes, rounded up. What a document
// needs with its factor to reach the floor is a byte for each code, rounded down.
class TextCeilings {
  static constexpr size_t CODES = 256;
  static constexpr uint8_t IMPOSSIBLE = 255;  // more than any document has
  // Factors can be so small that scores are next to zero, where floats are this far apart
  // and each product is rounded by up to that much.
  static constexpr double STEP = std::numeric_limits<float>::denorm_min();
  struct alignas(64) Table : std::array<uint8_t, CODES> {};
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
    Table text;
    Table wholeText;
    Table unit;
  };

  struct Field {
    const uint8_t* flat = nullptr;
    const NormsReader* packed = nullptr;
    Bytes unpacked;
    int32_t unpackedAt = -1;
    // Closeness by the sum of what one occurrence gives at each place.
    Table start;
    Table whole;
    // Closeness needs a run, and here all places are in the same one.
    bool together = false;
    bool used = false;
  };

  MemPool& pool;
  int32_t maxDoc;
  size_t places;
  std::span<Class> classes;  // by place, and there by field
  std::span<Field> fields;
  std::span<uint64_t> present;  // by place and field, of 64 documents
  std::span<uint64_t> literal;
  std::span<Bytes> units;       // by field, of the same documents
  double scale = 0.0;
  std::span<const float> omissions;  // the factors of documents that lack places
  ScoreFloorProvider& factors;
  std::span<const ScoreFloorProvider::Coded> coded;
  std::span<Table> deficits;    // of several factors, to add up
  std::array<double, CODES> highest;  // of the factor by its code, or by the sum of the deficits
  float floor = 0.0f;
  std::span<Table> needs;       // by the places that are lacked

  static uint8_t up(double value) { return (uint8_t)std::min(255.0, std::ceil(value)); }

  // At least the least float that is as precise as others, unless it is zero.
  static float normal(double price) {
    return price > 0.0 ? std::max((float)price, std::numeric_limits<float>::min()) : 0.0f;
  }

  void makeClass(Class& to, Prices256& text, Prices256& wholeText, Prices256& unit,
                 const ProximityPrices& prices, const TypoWeight& weight, IndexReader::Segment& segment, size_t edge) {
    const auto& from = weight.getEdges()[edge];
    const auto& planned = prices.plan.edges[edge];
    text.fill(0.0f);
    wholeText.fill(0.0f);
    unit.fill(0.0f);
    Field& field = fields[(size_t)to.field];
    double closeness = (double)prices.plan.weight * prices.fields[(size_t)to.field].factor;
    bool severalWhole = false;
    for (const auto* a : to.group->alternatives) {
      double lane = 0.0;
      for (const auto& l : prices.lanes) if (a->from <= l.reading) lane = std::max(lane, (double)l.factor);
      auto [norms, bm25] = a->bm25.at(pool, segment, weight.getField(a->field));
      if (norms && !field.used) {
        if (norms->isFlat()) field.flat = norms->flatBase();
        else if (norms->isByDoc() || norms->isConstant()) field.packed = norms;
      }
      field.used = true;
      const auto& label = planned.alternatives[(size_t)(a - from.alternatives.data())].label;
      const bool pair = a->completion && !a->completion->pairUpper.empty();
      to.literal |= label.literal && (!a->completion || pair);
      to.wholeLiteral |= label.literal;
      float highest = Prices::CandidatePrice{a}.highest(segment, weight, from.minNorm);
      std::array<JointTerm*, 2> frontiers = {};
      if (!a->completion && norms) {
        auto open = [&](const CachedTermInfo& term) {
          return pool.make<JointTerm>(*term.docsState((size_t)segment.ord), *norms, maxDoc);
        };
        if (!a->phrase) frontiers[0] = open(*a->info);
        else for (size_t i = 0; i < 2; i++) frontiers[i] = open(*a->halves[i]);
      }
      for (size_t n = 0; n < CODES; n++) {
        float one = completionPrice(a->weight, *bm25, (int32_t)n);
        float price = one;
        if (!a->completion) {
          price = highest;
          int32_t tf = INT32_MAX;
          for (auto* frontier : frontiers) if (frontier) tf = std::min(tf, frontier->at(true, 0).tf[n]);
          if (tf != INT32_MAX) {
            price = std::min(price, a->textPrice(roundedClauseScore(a->weight * bm25->score((float)std::max(tf, 1), (int32_t)n))));
          }
        }
        text[n] = std::max(text[n], normal(lane * price));
        wholeText[n] = std::max(wholeText[n], normal(lane * (a->completion ? a->textPrice(one, true) : price)));
        unit[n] = std::max(unit[n], (float)(lane * closeness * one));
      }
      if (a->completion && a->wholeCount(segment.ord) > 0) {
        if (to.whole) {
          severalWhole = true;
          continue;
        }
        to.whole = pool.make<DocsOnlyEnum>(*a->info->docsState((size_t)segment.ord));
        to.wholeDocs = pool.make<Matches::Bits>();
      }
    }
    // Of one word it is known who has it whole. With several, anyone may.
    if (severalWhole) {
      to.whole = nullptr;
      to.literal |= to.wholeLiteral;
      text = wholeText;
    }
    // No document has a length of 0 where lengths are known. It stands for all.
    bool known = field.flat || field.packed;
    for (auto* prices : {&text, &wholeText, &unit}) (*prices)[0] = *std::max_element(prices->begin() + known, prices->end());
  }

public:
  TextCeilings(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, const ProximityPrices& prices,
               const Matches& matches, ScoreFloorProvider& factors)
      : pool(pool), maxDoc(segment.maxDoc()), places(prices.paths.places()), fields(pool.make_span<Field>(prices.fields.size())),
        omissions(weight.getFactors().omissions), factors(factors), coded(factors.ceilings()) {
    std::vector<std::pair<size_t, Class>> found;  // with its edge
    matches.forGroups([&](size_t edge, int32_t first, int32_t count, const Matches::Group& group) {
      Class to{};
      to.group = &group;
      to.place = first;
      to.places = count;
      to.field = group.alternatives[0]->field;
      found.push_back({edge, to});
    });
    std::ranges::stable_sort(found, {}, [](const auto& f) { return std::pair(f.second.place, f.second.field); });
    classes = pool.make_span<Class>(found.size());
    present = pool.make_span<uint64_t>(places * fields.size());
    literal = pool.make_span<uint64_t>(places * fields.size());
    units = pool.make_span<Bytes>(fields.size());

    struct Made { Prices256 text, wholeText, unit; };
    std::vector<Made> made(found.size());
    std::vector<float> texts(places), once(places * fields.size());
    float tie = prices.tie;
    for (size_t c = 0; c < found.size(); c++) {
      classes[c] = found[c].second;
      auto& to = made[c];
      makeClass(classes[c], to.text, to.wholeText, to.unit, prices, weight, segment, found[c].first);
      float textMost = 0.0f, unitMost = 0.0f;
      for (size_t n = 0; n < CODES; n++) {
        if (tie > 0.0f) {
          float all = 1.0f + tie * (float)(fields.size() - 1);
          to.text[n] *= all;
          to.wholeText[n] *= all;
        }
        textMost = std::max({textMost, to.text[n], to.wholeText[n]});
        unitMost = std::max(unitMost, to.unit[n]);
      }
      size_t place = (size_t)classes[c].place;
      texts[place] = std::max(texts[place], textMost);
      auto& unit = once[place * fields.size() + (size_t)classes[c].field];
      unit = std::max(unit, unitMost);
    }

    const bool many = places > 1;
    double total = 0.0, closest = 0.0;
    for (float text : texts) total += text;
    std::vector<double> unitTotals(fields.size());
    auto share = [&](size_t f, bool whole) {
      const auto& shares = prices.fields[f].shares.forRun(many);
      float share = whole ? std::max(shares.start, shares.whole) : shares.start;
      return (double)(many ? std::max(1.0f, share) : share);
    };
    for (size_t f = 0; f < fields.size(); f++) {
      for (size_t p = 0; p < places; p++) unitTotals[f] += once[p * fields.size() + f];
      closest = std::max(closest, unitTotals[f] * share(f, true));
    }
    const double margin = 1.0 + 1e-5 + 1e-7 * (double)places;
    total = (total + closest) * margin;
    scale = total > 0.0 ? (IMPOSSIBLE - 1) / total : 0.0;
    for (size_t c = 0; c < classes.size(); c++) {
      double unitScale = 250.0 / std::max(unitTotals[(size_t)classes[c].field], (double)std::numeric_limits<float>::min());
      for (size_t n = 0; n < CODES; n++) {
        classes[c].text[n] = up((double)made[c].text[n] * margin * scale);
        classes[c].wholeText[n] = up((double)made[c].wholeText[n] * margin * scale);
        classes[c].unit[n] = up((double)made[c].unit[n] * unitScale);
      }
    }
    for (size_t f = 0; f < fields.size(); f++) {
      int32_t run = prices.plan.edges.empty() ? -1 : prices.plan.edges.front().geometry[f].run;
      fields[f].together = many && run >= 0 && std::ranges::all_of(prices.plan.edges, [&](const ProximityPlan::Edge& edge) {
        return edge.geometry[f].run == run;
      });
      for (size_t s = 0; s < CODES; s++) {
        double units = std::min(1.0, (double)s / 250.0) * unitTotals[f];
        if (s == CODES - 1) units = unitTotals[f];
        // Of several runs, any may be whole.
        fields[f].start[s] = up(units * share(f, many && !fields[f].together) * margin * scale);
        fields[f].whole[s] = up(units * share(f, true) * margin * scale);
      }
    }
    needs = pool.make_span<Table>(1 + TypoQuery::MAX_OMISSIONS);
    prepareFactors();
  }

private:
  // One factor is looked up by its code. For several, how far each is below its
  // highest is added up in steps, and the sum is the code.
  void prepareFactors() {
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
    for (size_t k = 0; k < needs.size(); k++) {
      for (size_t c = 0; c < CODES; c++) {
        double text = (((double)floor - STEP) / highest[c] - STEP) / omissions[k];
        needs[k][c] = (uint8_t)std::min(255.0, std::max(0.0, text * scale));
      }
    }
  }

  // The lengths of 64 documents, or null where they are not known: then 0 stands
  // for all.
  const uint8_t* lengths(Field& field, int32_t first) {
    if (field.flat) return field.flat + first;
    if (!field.packed) return nullptr;
    if (field.unpackedAt != first) {
      field.unpackedAt = first;
      std::array<int32_t, 64> docs;
      int32_t count = std::min(64, maxDoc - first);
      std::iota(docs.begin(), docs.begin() + count, first);
      field.packed->byDocValues(docs.data(), count, field.unpacked.data());
    }
    return field.unpacked.data();
  }

#if defined(__AVX512VBMI__)
  struct Codes {
    __m512i at;
    __mmask64 high;
    explicit Codes(__m512i at) : at(at), high(_mm512_movepi8_mask(at)) {}
  };
  static LUXIR_INLINE __m512i look(const Table& table, Codes codes) {
    const uint8_t* t = table.data();
    auto low = _mm512_permutex2var_epi8(_mm512_load_si512(t), codes.at, _mm512_load_si512(t + 64));
    auto high = _mm512_permutex2var_epi8(_mm512_load_si512(t + 128), codes.at, _mm512_load_si512(t + 192));
    return _mm512_mask_blend_epi8(codes.high, low, high);
  }

  uint64_t keepWord(size_t w, uint64_t docs, int32_t first, const Matches& matches,
                    std::span<const Matches::Bits> lacking, uint64_t& byFactor) {
    auto codeOf = [&](size_t i) { return Codes(_mm512_maskz_loadu_epi8(docs, coded[i].byDoc + first)); };
    Codes factor = codeOf(0);
    if (coded.size() > 1) {
      auto sum = look(deficits[0], factor);
      for (size_t i = 1; i < coded.size(); i++) sum = _mm512_adds_epu8(sum, look(deficits[i], codeOf(i)));
      factor = Codes(sum);
    }
    auto need = look(needs[0], factor);
    uint64_t left = docs & _mm512_cmplt_epu8_mask(need, _mm512_set1_epi8((char)IMPOSSIBLE));
    byFactor += (uint64_t)std::popcount(docs & ~left);
    if (left == 0) return 0;
    std::ranges::fill(present, 0);
    std::ranges::fill(literal, 0);
    for (Bytes& unit : units) _mm512_store_si512(unit.data(), _mm512_setzero_si512());
    auto sum = _mm512_setzero_si512();
    for (size_t c = 0; c < classes.size();) {
      int32_t place = classes[c].place;
      auto text = _mm512_setzero_si512();
      for (; c < classes.size() && classes[c].place == place;) {
        int32_t f = classes[c].field;
        Field& field = fields[(size_t)f];
        auto unit = _mm512_setzero_si512();
        const uint8_t* norms = lengths(field, first);
        Codes length(norms ? _mm512_maskz_loadu_epi8(left, norms) : _mm512_setzero_si512());
        for (; c < classes.size() && classes[c].place == place && classes[c].field == f; c++) {
          const Class& from = classes[c];
          const auto* bits = matches.bitsOf(*from.group);
          uint64_t here = bits ? (*bits)[w] & left : 0;
          if (here == 0) continue;
          auto price = look(from.text, length);
          uint64_t whole = from.whole ? here & (*from.wholeDocs)[w] : 0;
          if (whole) price = _mm512_mask_mov_epi8(price, whole, look(from.wholeText, length));
          text = _mm512_mask_max_epu8(text, here, text, price);
          unit = _mm512_mask_max_epu8(unit, here, unit, look(from.unit, length));
          uint64_t typed = from.literal ? here : from.wholeLiteral ? whole : 0;
          for (int32_t p = place; p < place + from.places; p++) {
            present[(size_t)p * fields.size() + (size_t)f] |= here;
            literal[(size_t)p * fields.size() + (size_t)f] |= typed;
          }
        }
        auto* sums = units[(size_t)f].data();
        _mm512_store_si512(sums, _mm512_adds_epu8(_mm512_load_si512(sums), unit));
      }
      sum = _mm512_adds_epu8(sum, text);
    }
    auto close = _mm512_setzero_si512();
    for (size_t f = 0; f < fields.size(); f++) {
      auto [any, whole] = together(f);
      if (any == 0) continue;
      Codes unit(_mm512_load_si512(units[f].data()));
      close = _mm512_mask_max_epu8(close, any, close, look(fields[f].start, unit));
      if (whole) close = _mm512_mask_max_epu8(close, whole, close, look(fields[f].whole, unit));
    }
    sum = _mm512_adds_epu8(sum, close);
    uint64_t kept = _mm512_mask_cmpge_epu8_mask(left, sum, need);
    for (size_t k = 0; k < lacking.size(); k++) {
      uint64_t lacks = lacking[k][w] & kept;
      if (lacks) kept &= ~lacks | _mm512_cmpge_epu8_mask(sum, look(needs[k + 1], factor));
    }
    assert(kept == keepDocs(w, left, first, matches, lacking));
    return kept;
  }
#else
  uint64_t keepWord(size_t w, uint64_t docs, int32_t first, const Matches& matches,
                    std::span<const Matches::Bits> lacking, uint64_t& byFactor) {
    uint64_t left = 0;
    for (uint64_t rest = docs; rest; rest &= rest - 1) {
      int bit = std::countr_zero(rest);
      left |= (uint64_t)(needs[0][factorAt(first + bit)] < IMPOSSIBLE) << bit;
    }
    byFactor += (uint64_t)std::popcount(docs & ~left);
    return left ? keepDocs(w, left, first, matches, lacking) : 0;
  }
#endif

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

  size_t factorAt(int32_t doc) const {
    if (coded.size() == 1) return coded[0].byDoc[doc];
    size_t sum = 0;
    for (size_t i = 0; i < coded.size(); i++) sum += deficits[i][coded[i].byDoc[doc]];
    return std::min(sum, CODES - 1);
  }

  // As the above, a document at a time.
  uint64_t keepDocs(size_t w, uint64_t docs, int32_t first, const Matches& matches, std::span<const Matches::Bits> lacking) {
    std::ranges::fill(present, 0);
    std::ranges::fill(literal, 0);
    Bytes sums{};
    std::ranges::fill(units, Bytes{});
    auto raise = [](uint8_t& to, uint8_t value) { to = std::max(to, value); };
    auto addTo = [](uint8_t& to, uint8_t value) { to = (uint8_t)std::min(255, to + value); };
    for (size_t c = 0; c < classes.size();) {
      int32_t place = classes[c].place;
      Bytes text{};
      while (c < classes.size() && classes[c].place == place) {
        int32_t f = classes[c].field;
        const uint8_t* norms = lengths(fields[(size_t)f], first);
        Bytes unit{};
        for (; c < classes.size() && classes[c].place == place && classes[c].field == f; c++) {
          const Class& from = classes[c];
          const auto* bits = matches.bitsOf(*from.group);
          uint64_t here = bits ? (*bits)[w] & docs : 0;
          uint64_t whole = from.whole ? here & (*from.wholeDocs)[w] : 0;
          for (uint64_t rest = here; rest; rest &= rest - 1) {
            auto i = (size_t)std::countr_zero(rest);
            size_t n = norms ? norms[i] : 0;
            raise(text[i], (whole >> i & 1 ? from.wholeText : from.text)[n]);
            raise(unit[i], from.unit[n]);
          }
          uint64_t typed = from.literal ? here : from.wholeLiteral ? whole : 0;
          for (int32_t p = place; p < place + from.places; p++) {
            present[(size_t)p * fields.size() + (size_t)f] |= here;
            literal[(size_t)p * fields.size() + (size_t)f] |= typed;
          }
        }
        for (size_t i = 0; i < 64; i++) addTo(units[(size_t)f][i], unit[i]);
      }
      for (size_t i = 0; i < 64; i++) addTo(sums[i], text[i]);
    }
    Bytes close{};
    for (size_t f = 0; f < fields.size(); f++) {
      auto [any, whole] = together(f);
      for (uint64_t rest = any & docs; rest; rest &= rest - 1) {
        auto i = (size_t)std::countr_zero(rest);
        raise(close[i], fields[f].start[units[f][i]]);
        if (whole >> i & 1) raise(close[i], fields[f].whole[units[f][i]]);
      }
    }
    uint64_t kept = 0;
    for (uint64_t rest = docs; rest; rest &= rest - 1) {
      auto i = (size_t)std::countr_zero(rest);
      addTo(sums[i], close[i]);
      size_t factor = factorAt(first + (int32_t)i);
      bool keeps = sums[i] >= needs[0][factor];
      for (size_t k = 0; k < lacking.size(); k++) {
        if (lacking[k][w] >> i & 1) keeps &= sums[i] >= needs[k + 1][factor];
      }
      kept |= (uint64_t)keeps << i;
    }
    return kept;
  }

public:
  // Drops the documents of a window that cannot reach the floor of the parent.
  // lacking tells which ones lack so many places.
  void keep(std::span<uint64_t> bits, int32_t start, int32_t end, const Matches& matches,
            std::span<const Matches::Bits> lacking) {
    float to = factors.floor();
    if (!(to > 0.0f)) return;
    setFloor(to);
    for (Class& from : classes) {
      if (!from.whole || !matches.bitsOf(*from.group)) continue;
      std::fill_n(from.wholeDocs->begin(), bits.size(), 0);
      if (from.whole->docId() < start) from.whole->advance(start);
      if (from.whole->docId() < end) from.whole->intoBitSet(*from.wholeDocs, start, end);
    }
    uint64_t byFactor = 0;
    for (size_t w = 0; w < bits.size(); w++) {
      if (bits[w]) bits[w] = keepWord(w, bits[w], start + (int32_t)(w * 64), matches, lacking, byFactor);
    }
    if (SkipStats::enabled) SkipStats::typoFactorCuts += (int64_t)byFactor;
  }
};
