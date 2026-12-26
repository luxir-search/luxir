// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The scan over many heads at once, one per byte lane. Included inside each
// kernel's namespace and target region (TermHeadsKernel.cpp), which defines
//   Vec, Mask                W lanes of small numbers or codes; a flag per lane
//   load, store, splat
//   add(a, b), least(a, b)   lanes below 128
//   equal(a, b)              any bytes
//   both(m, n)
//   pick(m, a, b)            a where m is set, b elsewhere
//   within(v, limit)         flags of the lanes at or below limit, as bits
//   flags(m)                 the same bits for a mask
//   LANE_SHIFT               log2 of the bits per lane in those

// Larger than any distance, and still below 128 after a few more edits.
constexpr uint8_t FAR = 0x40;

constexpr uint64_t validLanes(size_t count) {
  return count >= W ? ~0ull : (1ull << (count << LANE_SHIFT)) - 1;
}

// Runs the edit distance matrix of the pattern against W heads, a column per
// code point. Only cells at most K off the diagonal can stay within K edits, so
// a column is a band of 2K + 1 cells: cell b of column j is row j - K + b.
//
// Reports lanes whose distance is final (`best` holds it) and lanes that are
// still open: more of the term can bring them within K, or closer.
template <int K, bool PREFIX, class Emit>
inline LUXIR_INLINE void scanGroup(const Pattern& p, const Vec* codes, const uint8_t* const* columns, size_t at,
                            int depth, int firstCheck, uint64_t valid, Emit&& emit) {
  constexpr int BAND = 2 * K + 1;
  const Vec one = splat(1);
  const Vec far = splat(FAR);
  const Vec padding = splat(PADDING);
  Vec row[BAND + 1];     // The previous column,
  Vec plus[BAND + 1];    // that plus one edit,
  Vec before[BAND + 1];  // and the column before it plus one edit.
  Mask same[BAND + 1];   // Previous column: the head's unit equals the row's.
  for (int b = 0; b <= BAND; b++) {
    int i = b - K;
    row[b] = b < BAND && i >= 0 && i <= p.units ? splat((uint8_t)i) : far;
    plus[b] = add(row[b], one);
    before[b] = far;
    same[b] = NONE;
  }
  // The empty beginning of a term is n edits from the pattern.
  Vec best = PREFIX && p.units <= K ? splat((uint8_t)p.units) : far;
  Vec closest = splat(0);
  uint64_t open = valid;
  for (int j = 1; j <= depth; j++) {
    Vec unit = load(columns[j - 1] + at);
    Mask ended = equal(unit, padding);
    if constexpr (!PREFIX) {
      int b = p.units - (j - 1) + K;
      if (b >= 0 && b < BAND) best = least(best, pick(ended, row[b], far));
    }
    Vec next[BAND + 1];
    Vec nextPlus[BAND + 1];
    Mask now[BAND + 1];
    next[BAND] = nextPlus[BAND] = far;
    now[BAND] = NONE;
    closest = far;
    for (int b = 0; b < BAND; b++) {
      int i = j - K + b;
      now[b] = NONE;
      if (i < 0 || i > p.units) {
        next[b] = nextPlus[b] = far;
        continue;
      }
      Vec v;
      if (i == 0) {
        v = splat((uint8_t)j);
      } else {
        now[b] = equal(unit, codes[i - 1]);
        v = least(pick(now[b], row[b], plus[b]), plus[b + 1]);
        if (b > 0) v = least(v, nextPlus[b - 1]);
        // A swap ends here when this unit is the row above's and the previous
        // unit was this row's. In the outer cells it is out of reach.
        if (p.swaps && b > 0 && b < BAND - 1) {
          v = least(v, pick(both(now[b - 1], same[b + 1]), before[b], far));
        }
      }
      v = pick(ended, far, v);
      next[b] = v;
      nextPlus[b] = add(v, one);
      closest = least(closest, v);
    }
    if constexpr (PREFIX) {
      int b = p.units - j + K;
      if (b >= 0 && b < BAND) best = least(best, next[b]);
    }
    if (j >= firstCheck) {
      open = within(closest, K) & valid;
      if (!open) break;
    }
    for (int b = 0; b <= BAND; b++) {
      before[b] = plus[b];
      row[b] = next[b];
      plus[b] = nextPlus[b];
      same[b] = now[b];
    }
  }
  uint64_t final = within(best, K) & valid;
  if constexpr (PREFIX) open &= ~flags(equal(least(closest, best), best));
  if (final | open) emit(at, final & ~open, open, best);
}

// Returns how many lanes have the pattern's lead. Only those are compared.
// Without a LEAD, the depth of the matrix is known when this is compiled.
template <int K, bool PREFIX, bool LEAD, class Emit>
inline LUXIR_INLINE uint64_t scanLanes(const Pattern& p, const uint8_t* const* columns, int depth, int firstCheck,
                            size_t lanes, Emit&& emit) {
  Vec codes[Pattern::MAX_UNITS];
  for (int i = 0; i < Pattern::MAX_UNITS; i++) codes[i] = splat(p.codes[(size_t)i]);
  Vec leadCodes[TOP_UNITS];
  const int lead = LEAD ? p.leadUnits : 0;
  for (int c = 0; c < lead; c++) leadCodes[c] = splat(p.lead[(size_t)c]);
  uint64_t compared = LEAD ? 0 : lanes;
  auto group = [&](const uint8_t* const* from, size_t first, uint64_t valid, auto&& found) LUXIR_INLINE {
    if constexpr (LEAD) {
      for (int c = 0; c < lead; c++) valid &= flags(equal(load(from[c] + first), leadCodes[c]));
      if (!valid) return;
      compared += (uint64_t)__builtin_popcountll(valid);
    }
    scanGroup<K, PREFIX>(p, codes, from + lead, first, depth - lead, firstCheck - lead, valid, found);
  };
  size_t at = 0;
  for (; at + W <= lanes; at += W) group(columns, at, validLanes(W), emit);
  if (at == lanes) return compared;
  uint8_t tail[UNITS][W] = {};
  const uint8_t* tails[UNITS];
  for (int c = 0; c < depth; c++) {
    std::memcpy(tail[c], columns[c] + at, lanes - at);
    tails[c] = tail[c];
  }
  group(tails, 0, validLanes(lanes - at),
        [&](size_t, uint64_t final, uint64_t open, Vec best) { emit(at, final, open, best); });
  return compared;
}

// Collects the heads of open tops into dense columns. The table keeps a top's
// codes once, so they are spread over its heads here.
class Batch {
  static constexpr size_t LANES = 2048;
  static constexpr size_t ROOM = LANES + CHUNK + W;
  alignas(64) uint8_t columns[UNITS][ROOM];
  uint32_t pieceLane[LANES + 1];  // First lane of each piece,
  uint32_t pieceHead[LANES + 1];  // and the head it holds.
  size_t pieces = 0;
  size_t lanes = 0;

public:
  uint64_t added = 0;

  LUXIR_INLINE bool full() const { return lanes >= LANES; }

  LUXIR_INLINE void add(const Table& table, uint32_t top, uint32_t head, size_t count) {
    const uint8_t* codes = table.codes + (size_t)(UNITS - TOP_UNITS) * head;
    pieceLane[pieces] = (uint32_t)lanes;
    pieceHead[pieces++] = head;
    for (int c = 0; c < TOP_UNITS; c++) {
      Vec unit = splat(table.topCodes[(size_t)c * table.tops + top]);
      for (size_t x = 0; x < count; x += W) store(columns[c] + lanes + x, unit);
    }
    for (int c = TOP_UNITS; c < UNITS; c++) {
      const uint8_t* from = codes + (size_t)(c - TOP_UNITS) * count;
      for (size_t x = 0; x < count; x += W) store(columns[c] + lanes + x, load(from + x));
    }
    lanes += count;
    added += count;
  }

  template <int K, bool PREFIX, bool LEAD>
  void scan(const Pattern& p, Ranges& out) {
    const uint8_t* from[UNITS];
    for (int c = 0; c < UNITS; c++) from[c] = columns[c];
    size_t piece = 0;
    pieceLane[pieces] = (uint32_t)lanes;
    // Every head here passed the scan of the tops, so none is dead before then.
    scanLanes<K, PREFIX, LEAD>(p, from, UNITS, TOP_UNITS + 1, lanes,
                         [&](size_t at, uint64_t final, uint64_t open, Vec best) {
      alignas(64) uint8_t edits[W];
      store(edits, best);
      for (uint64_t left = final | open; left; left &= left - 1) {
        int bit = __builtin_ctzll(left);
        size_t lane = at + ((size_t)bit >> LANE_SHIFT);
        while (pieceLane[piece + 1] <= lane) piece++;
        uint32_t head = pieceHead[piece] + (uint32_t)(lane - pieceLane[piece]);
        bool known = p.exact && !((open >> bit) & 1);
        out.add(head, head + 1, known ? (int32_t)edits[lane - at] : Range::UNKNOWN);
      }
    });
    pieces = lanes = 0;
  }
};

template <int K, bool PREFIX, bool LEAD>
uint64_t scan(const Table& table, const Pattern& p, Ranges& tops, Ranges& heads) {
  Batch batch;
  const uint8_t* columns[TOP_UNITS];
  for (int c = 0; c < TOP_UNITS; c++) columns[c] = table.topCodes + (size_t)c * table.tops + table.firstTop;
  auto start = [&](size_t top) {
    uint32_t head;
    std::memcpy(&head, table.topStarts + top * sizeof(head), sizeof(head));
    return head;
  };
  uint64_t compared = scanLanes<K, PREFIX, LEAD>(p, columns, TOP_UNITS, TOP_UNITS - 1, table.endTop - table.firstTop,
                                           [&](size_t at, uint64_t final, uint64_t open, Vec best) {
    alignas(64) uint8_t edits[W];
    store(edits, best);
    for (uint64_t left = final | open; left; left &= left - 1) {
      int bit = __builtin_ctzll(left);
      size_t lane = (size_t)bit >> LANE_SHIFT;
      size_t top = table.firstTop + at + lane;
      uint32_t head = start(top);
      uint32_t end = start(top + 1);
      if (!((open >> bit) & 1)) {
        tops.add(head, end, p.exact ? (int32_t)edits[lane] : Range::UNKNOWN);
        continue;
      }
      while (head < end) {
        if (batch.full()) batch.template scan<K, PREFIX, LEAD>(p, heads);
        uint32_t count = end - head < CHUNK ? end - head : (uint32_t)CHUNK;
        batch.add(table, (uint32_t)top, head, count);
        head += count;
      }
    }
  });
  batch.template scan<K, PREFIX, LEAD>(p, heads);
  return compared + batch.added;
}

template <int K, bool PREFIX>
uint64_t scan(const Table& table, const Pattern& p, Ranges& tops, Ranges& heads) {
  return p.leadUnits ? scan<K, PREFIX, true>(table, p, tops, heads) : scan<K, PREFIX, false>(table, p, tops, heads);
}

uint64_t scan(const Table& table, const Pattern& p, Ranges& tops, Ranges& heads) {
  if (p.edits == 1) return p.prefix ? scan<1, true>(table, p, tops, heads) : scan<1, false>(table, p, tops, heads);
  return p.prefix ? scan<2, true>(table, p, tops, heads) : scan<2, false>(table, p, tops, heads);
}
