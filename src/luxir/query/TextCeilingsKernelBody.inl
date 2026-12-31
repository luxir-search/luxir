// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Included by TextCeilingsKernel.cpp in the namespace of each level, which has its ByteBlock.

class Keeper {
  // Documents of several words side by side. A factor leaves few of a word, and there may be
  // few matches to begin with, while 64 are asked for the price of one.
  struct Packed {
    // Up to so many of a word: if there are more, two such words do not fit together. To
    // move that many one after another costs more than it saves.
    static constexpr int32_t MOST = ByteBlock::GATHERS_AT_ONCE ? 32 : 12;
    struct alignas(64) Row : std::array<uint8_t, 2 * 64> {};  // up to 64 are written behind those that are there
    struct Part {
      size_t word;
      int32_t first;  // document of it
      int32_t at;
      uint64_t docs;
    };

    int32_t size = 0;  // in documents
    size_t count = 0;  // of the words that they are from
    std::array<Part, 64> parts;
    Row factor;
  };

  State& state;
  Packed packed;

  static ByteBlock blockOf(const Bytes& bytes) { return ByteBlock::load(bytes.data()); }

  // Of 64 documents from this one on, what a column has for them.
  ByteBlock codes(const uint8_t* byDoc, int32_t first) const {
    if (first + 64 <= state.maxDoc) return ByteBlock::load(byDoc + first);
    Bytes last{};
    std::memcpy(last.data(), byDoc + first, (size_t)(state.maxDoc - first));
    return blockOf(last);
  }

  // Their lengths, or 0, which stands for all, where those are not known.
  ByteBlock lengths(const Field& field, int32_t first) const {
    if (field.flat) return codes(field.flat, first);
    if (!field.packed) return ByteBlock::fill(0);
    std::array<int32_t, 64> docs;
    Bytes unpacked;
    int32_t count = std::min(64, state.maxDoc - first);
    for (int32_t i = 0; i < count; i++) docs[(size_t)i] = first + i;
    field.packed->byDocValues(docs.data(), count, unpacked.data());
    return blockOf(unpacked);
  }

  ByteBlock lengths(const Field& field, std::span<const typename Packed::Part> parts) const {
    if (!field.flat && !field.packed) return ByteBlock::fill(0);
    typename Packed::Row row;
    if (field.flat) {
      for (const auto& part : parts) ByteBlock::gather(field.flat + part.first, part.docs, row.data() + part.at);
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

  // Where closeness is possible at all in a field, and where whole can count.
  template<bool Missing = false>
  std::pair<uint64_t, uint64_t> together(size_t f, uint64_t complete, const Word& word, uint64_t relaxed = 0) const {
    const size_t fields = state.fields.size();
    uint64_t once = 0, twice = 0, whole = ~0ull;
    uint64_t one = 0, two = 0, three = 0;
    const auto& field = state.fields[f];
    for (size_t p = 0; p < state.places; p++) {
      uint64_t here = state.present[p * fields + f];
      uint64_t literal = state.literal[p * fields + f];
      twice |= once & here;
      once |= here;
      whole &= literal;
      if constexpr (Missing) {
        uint64_t absent = ~literal;
        three |= two & absent;
        two |= one & absent;
        one |= absent;
      }
    }
    uint64_t any = complete & (field.together ? twice : once);
    whole &= complete;
    if constexpr (Missing) {
      any |= relaxed & field.telling & (field.together || !field.single ? twice : once);
      // In one run all but the omitted places need a literal. With several
      // runs the start table already allows the whole share.
      if (field.together) {
        whole |= word.lacking[0] & ~two;
        if (state.omitted > 1) whole |= word.lacking[1] & ~three;
      }
    }
    return {any, any & whole};
  }

  uint64_t twoBeforeLast() const {
    const size_t fields = state.fields.size();
    uint64_t once = 0, twice = 0;
    for (size_t p = 0; p + 1 < state.places; ++p) {
      uint64_t here = 0;
      for (size_t f = 0; f < fields; ++f) {
        size_t at = p * fields + f;
        here |= state.present[at] | state.literal[at];
      }
      twice |= once & here;
      once |= here;
    }
    return twice;
  }

  // Of a word those that can reach the floor by their factors, whose codes of `needs` it
  // gives, if they had the most that a document can have that lacks as many places.
  uint64_t keepByFactor(uint64_t docs, size_t w, int32_t first) {
    const auto coded = state.coded;
    auto to = codes(coded[0].byDoc, first);
    if (coded.size() > 1) {
      to = ByteBlock::look(state.deficits[0], to, docs);
      for (size_t i = 1; i < coded.size(); i++) {
        to = add(to, ByteBlock::look(state.deficits[i], codes(coded[i].byDoc, first), docs));
      }
    }
    to.store(state.word.factor.data());
    uint64_t drops = 0, complete = docs;
    for (size_t k = state.omitted + 1; k-- > 0;) {
      uint64_t of = k == 0 ? complete : state.lacking[k - 1][w] & docs;
      if (of == 0) continue;
      complete &= ~of;
      drops |= of & atLeast(ByteBlock::look(state.hopeless[k], to, of), ByteBlock::fill(1));
    }
    return docs & ~drops;
  }

  // Of a word of the window.
  void gather(size_t w, int32_t first) {
    Word& word = state.word;
    state.round++;
    for (size_t c = 0; c < state.count; c++) {
      const Class& from = *state.found[c];
      uint64_t here = word.here[c] = from.bits[w] & word.docs;
      word.whole[c] = here && from.wholeBits ? here & from.wholeBits[w] : 0;
      Field& field = state.fields[(size_t)from.field];
      if (here == 0 || field.round == state.round) continue;
      lengths(field, first).store(word.lengths[(size_t)from.field].data());
      field.round = state.round;
    }
    for (size_t k = 0; k < state.omitted; k++) word.lacking[k] = state.lacking[k][w] & word.docs;
  }

  // The documents of a word by the strictest reading that they can have.
  using Read = std::array<uint64_t, READINGS>;

  // A document with all places has some reading only if that allows one of its words at each.
  Read readingsOf(const Word& word, uint64_t complete) const {
    Read out{word.docs};
    Read freer{};  // those that need a freer one than each
    for (int32_t place = 0; place < (int32_t)state.places; place++) {
      Read allowed{};
      for (size_t c = 0; c < state.count; c++) {
        const Class& from = *state.found[c];
        if (from.place <= place && place < from.place + from.places) allowed[from.reading] |= word.here[c];
      }
      for (size_t r = 1; r < READINGS; r++) allowed[r] |= allowed[r - 1];
      for (size_t r = 0; r < READINGS; r++) freer[r] |= allowed.back() & ~allowed[r];
    }
    for (size_t r = 1; r < READINGS; r++) {
      out[r] = complete & freer[r - 1] & ~freer[r];
      out[0] &= ~out[r];
    }
    return out;
  }

  // The higher of what there was and what those that are asked for have by their reading, or
  // by the strictest one.
  static ByteBlock raise(ByteBlock to, const ByReading& tables, uint8_t strictest, const Bytes& codes, uint64_t docs,
                         const Read* read) {
    for (size_t r = READINGS - 1; read && r > strictest; r--) {
      uint64_t those = docs & (*read)[r];
      if (those == 0) continue;
      to = most(to, ByteBlock::look(tables[r], blockOf(codes), those));
      docs &= ~those;
    }
    return docs ? most(to, ByteBlock::look(tables[strictest], blockOf(codes), docs)) : to;
  }

  // Those that can reach the floor by what they have of the text, and their factors. Few can
  // with the strictest reading of each word, and only for them it matters which one they have.
  uint64_t keepWord(const Word& word) {
    const uint64_t kept = keepRead(word, nullptr);
    if (!state.byReading) return kept;
    uint64_t complete = kept;
    for (size_t k = 0; k < state.omitted; k++) complete &= ~word.lacking[k];
    if (complete == 0) return kept;
    const Read read = readingsOf(word, complete);
    return read[0] == word.docs ? kept : kept & keepRead(word, &read);
  }

  uint64_t keepRead(const Word& word, const Read* read) {
    const size_t count = state.count, fields = state.fields.size();
    const float tie = state.tie;
    const auto found = state.found;
    uint64_t lacks = 0;
    for (size_t k = 0; k < state.omitted; k++) lacks |= word.lacking[k];
    const uint64_t complete = word.docs & ~lacks;
    uint64_t relaxed = 0;
    const size_t positional = std::min(state.omitted, state.positionalOmissions);
    for (size_t k = 0; k < positional; ++k) relaxed |= word.lacking[k];
    const bool close = state.close && (complete | relaxed) != 0;
    if (close) {
      std::ranges::fill(state.present, 0);
      std::ranges::fill(state.literal, 0);
      for (size_t at : state.optional) state.literal[at] = ~0ull;
      for (Bytes& unit : state.units) ByteBlock::fill(0).store(unit.data());
      for (auto& field : state.fields) field.telling = 0;
    }
    auto sum = ByteBlock::fill(0);
    for (size_t c = 0; c < count;) {
      int32_t place = found[c]->place;
      auto highest = ByteBlock::fill(0), all = ByteBlock::fill(0);
      while (c < count && found[c]->place == place) {
        auto f = (size_t)found[c]->field;
        const Bytes& lengths = word.lengths[f];
        auto text = ByteBlock::fill(0), unit = ByteBlock::fill(0);
        bool any = false;
        for (; c < count && found[c]->place == place && (size_t)found[c]->field == f; c++) {
          const Class& from = *found[c];
          uint64_t here = word.here[c], whole = word.whole[c];
          if (here == 0) continue;
          any = true;
          text = raise(text, from.text, from.reading, lengths, here, read);
          if (whole) text = raise(text, from.wholeText, from.reading, lengths, whole, read);
          if (!close) continue;
          unit = raise(unit, from.unit, from.reading, lengths, here, read);
          uint64_t typed = from.literal ? here : from.wholeLiteral ? whole : 0;
          if (!from.everyday) state.fields[f].telling |= here;
          for (int32_t p = place; p < place + from.places; p++) {
            state.present[(size_t)p * fields + f] |= here;
            state.literal[(size_t)p * fields + f] |= typed;
          }
        }
        if (!any) continue;
        highest = most(highest, text);
        if (tie > 0.0f) all = add(all, tie < 1.0f ? ByteBlock::look(state.others, text, word.docs) : text);
        if (close) add(blockOf(state.units[f]), unit).store(state.units[f].data());
      }
      if (tie == 0.0f) sum = add(sum, highest);
      else sum = add(sum, tie < 1.0f ? add(all, ByteBlock::look(state.best, highest, word.docs)) : all);
    }
    auto extra = ByteBlock::fill(0);
    if (relaxed && state.shortLast && state.places - 2 <= positional) {
      // At this level the short beginning can only be the omitted place.
      size_t k = state.places - 2;
      relaxed &= ~word.lacking[k - 1] | twoBeforeLast();
    }
    for (size_t f = 0; close && f < fields; f++) {
      auto [any, whole] = relaxed ? together<true>(f, complete, word, relaxed) : together(f, complete, word);
      if (any == 0) continue;
      extra = most(extra, ByteBlock::look(state.fields[f].start, blockOf(state.units[f]), any));
      if (whole) extra = most(extra, ByteBlock::look(state.fields[f].whole, blockOf(state.units[f]), whole));
    }
    if (close) sum = add(sum, extra);  // The lookups leave zero outside the eligible masks.
    // What lacks some places needs more of the others.
    uint64_t kept = 0;
    for (size_t k = 0; k <= state.omitted; k++) {
      uint64_t of = k == 0 ? complete : word.lacking[k - 1];
      if (of == 0) continue;
      const ByteTable& needs = state.needs[k];
      auto need = state.coded.empty() ? ByteBlock::fill(needs[0]) : ByteBlock::look(needs, blockOf(word.factor), of);
      kept |= of & atLeast(sum, need);
    }
    return kept;
  }

  // Adds those of a word of the window.
  void pack(size_t w, uint64_t docs, int32_t first) {
    if (!state.coded.empty()) ByteBlock::gather(state.word.factor.data(), docs, packed.factor.data() + packed.size);
    packed.parts[packed.count++] = {w, first, packed.size, docs};
    packed.size += std::popcount(docs);
  }

  // What some words of the window have for those that are packed.
  static uint64_t extract(const uint64_t* bits, std::span<const typename Packed::Part> parts) {
    uint64_t out = 0;
    for (const auto& part : parts) out |= screaming::BitSet::extractBits(bits[part.word], part.docs) << part.at;
    return out;
  }

  // Asks for those that are packed, and tells the words that they are from.
  void keepPacked(std::span<uint64_t> bits) {
    if (packed.size == 0) return;
    const auto parts = std::span<const typename Packed::Part>(packed.parts).first(packed.count);
    Word& all = state.side;
    all.docs = packed.size == 64 ? ~0ull : (1ull << packed.size) - 1;
    if (!state.coded.empty()) ByteBlock::load(packed.factor.data()).store(all.factor.data());
    state.round++;
    for (size_t c = 0; c < state.count; c++) {
      const Class& from = *state.found[c];
      all.here[c] = extract(from.bits, parts);
      all.whole[c] = all.here[c] && from.wholeBits ? all.here[c] & extract(from.wholeBits, parts) : 0;
      Field& field = state.fields[(size_t)from.field];
      if (all.here[c] == 0 || field.round == state.round) continue;
      lengths(field, parts).store(all.lengths[(size_t)from.field].data());
      field.round = state.round;
    }
    for (size_t k = 0; k < state.omitted; k++) all.lacking[k] = extract(state.lacking[k], parts);
    uint64_t kept = keepWord(all);
    for (const auto& part : parts) bits[part.word] = screaming::BitSet::depositBits(kept >> part.at, part.docs);
    packed.size = 0;
    packed.count = 0;
  }

public:
  explicit Keeper(State& state) : state(state) {}

  uint64_t keep(std::span<uint64_t> bits, int32_t start) {
    uint64_t byFactor = 0;
    for (size_t w = 0; w < bits.size(); w++) {
      if (bits[w] == 0) continue;
      int32_t first = start + (int32_t)(w * 64);
      const uint64_t docs = state.word.docs = state.coded.empty() ? bits[w] : keepByFactor(bits[w], w, first);
      byFactor += (uint64_t)std::popcount(bits[w] & ~docs);
      bits[w] = 0;
      const int32_t many = std::popcount(docs);
      if (many == 0) continue;
      if (many > Packed::MOST) {
        gather(w, first);
        bits[w] = keepWord(state.word);
        continue;
      }
      if (packed.size + many > 64) keepPacked(bits);
      pack(w, docs, first);
    }
    keepPacked(bits);
    return byFactor;
  }
};

uint64_t keep(State& state, std::span<uint64_t> bits, int32_t start) { return Keeper(state).keep(bits, start); }
