// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Which windows ahead can still have a document with a given score or more, the
// floor. Terms are looked at for many windows together: what that costs is to open
// them, and to pass over their blocks once.
//
// It is held against what there is to save, which is to read and score matches. How
// many of them are ahead is told by the windows that were read, and how many of them
// are scored by the clauses beside the text and the codes of a factor, which both may
// leave few. A look has to cost less than the matches it is about, and is taken only if
// those before it cost no more than they saved and a small share of the matches read: a
// query that nothing can be passed over for loses only that share and one look. Without
// a look windows are taken to have the most that there is in the segment.
template<class Pricing>
class Outlook {
  // From afar windows are as wide as those that are read. From close up they are as
  // narrow as a block of a word that is in every other document.
  static constexpr int WIDE = std::countr_zero((uint32_t)Matches::WINDOW_SIZE);
  static constexpr int NARROW = std::countr_zero((uint32_t)Postings::DOCS_BLOCK_SIZE) + 1;
  static constexpr int WORD = 6;
  static constexpr size_t MAX_PARTS = (1u << (WIDE - WORD)) + 1;  // a window can start mid-word
  static constexpr size_t FIRST = 8;  // windows from afar, then four times as many each time
  // Measured in matches: what a term costs, and what each of its blocks does. A list
  // that has more blocks than there are matches is looked at by groups of them.
  static constexpr double TERM = 4;
  static constexpr double BLOCK = 0.25;
  static constexpr double NORM_WORD = 0.125;
  static constexpr double SHARE = 1.0 / 32;
  static constexpr double READ = 1.0 / 16;  // a match that is read and not scored
  static constexpr double CODES = 0.25;     // to ask 64 documents for the most by their factors
  static constexpr double TEXTS = 1.0;      // and by their texts
  // A match whose closeness is not asked, as it lacks a place: if it has words, or only the
  // beginning of one.
  static constexpr double WORDS = 0.1;
  static constexpr double BEGUN = 0.025;

  using Limits = Prices::Limits;

  // Of the looks from one distance, in matches.
  struct Account {
    double spent = 0;
    double saved = 0;
  };

  Pricing& prices;
  int32_t maxDoc;
  double scoredShare;  // of the matches, by the clauses beside the text
  double lackingPrice;
  bool singlePlace;
  size_t many = FIRST;
  Account far;
  std::array<Account, 2> close;  // coarse parts, or word masks for one place
  Account ceilings;
  Windows windows;
  bool looked = false;  // at these windows
  int32_t passed = 0;   // the documents before this one cannot have floor
  std::array<Prices::Floats, std::tuple_size_v<Limits>> wide;    // their limits
  std::array<Prices::Floats, std::tuple_size_v<Limits>> narrow;  // and of the parts of one
  int64_t docsRead = 0;
  int64_t matchesRead = 0;
  double toPrice = 0;  // what they would cost, in those that have their closeness asked

  std::span<Prices::Floats> byLimit(std::array<Prices::Floats, std::tuple_size_v<Limits>>& limits) const {
    return std::span(limits).first(prices.limits());
  }

  Limits limitsOf(const std::array<Prices::Floats, std::tuple_size_v<Limits>>& limits, size_t window) const {
    Limits out;
    out.fill(NO_MATCH);
    for (size_t l = 0; l < prices.limits(); l++) out[l] = limits[l][window];
    return out;
  }

  // What a match costs on average. Before it is gathered it may be one of those that the
  // ceilings drop, which have no price.
  double worth(bool gathered) const {
    double left = gathered || toPrice == 0 ? 1.0 : 1.0 - ceilings.saved / toPrice;
    return READ + (1.0 - READ) * scoredShare * left;
  }

  // Whether to look at docs documents side by side, so many of which are to be read.
  // Then it is paid.
  bool affords(Account& account, uint32_t lanes, double toRead, int64_t docs, int64_t mostBlocks,
               size_t masks = 0, bool gathered = false) {
    double each = worth(gathered);
    bool pays = each * (account.saved + (double)matchesRead * SHARE) > account.spent;
    double most = pays ? each * toRead : 0.0;
    double cost = (double)prices.countTerms(lanes) * TERM;
    if (cost <= most) cost += (double)prices.countBlocks(lanes, mostBlocks) * BLOCK * (double)docs / maxDoc;
    if (masks) cost += (double)masks * (double)((docs + 63) / 64) * NORM_WORD;
    if (cost > most && !TypoQuery::lookAheadForTests) return false;
    account.spent += cost;
    return true;
  }

  // Looks at windows from the one with this document on.
  void look(int32_t doc, float floor) {
    uint32_t lanes = prices.lanesFrom(prices.getHighest(), floor);
    windows = {.base = doc >> WIDE << WIDE, .shift = WIDE};
    windows.end = (int32_t)std::min<int64_t>(maxDoc, (int64_t)windows.base + ((int64_t)many << WIDE));
    int64_t mostBlocks = (int64_t)expect(maxDoc);
    looked = affords(far, lanes, expect(windows.end - doc), windows.end - doc, mostBlocks, prices.farMasks());
    if (!looked) return;
    prices.look(windows, Outline::FAR, lanes, mostBlocks, byLimit(wide), nullptr, floor);
    for (size_t w = 0; w < windows.count(); w++) {
      if (prices.lanesFrom(limitsOf(wide, w), floor) == 0) far.saved += expect(1 << WIDE);
    }
    many = std::min(many * 4, (size_t)Prices::BATCH);
  }

public:
  // Documents side by side, and the most that one of them can have.
  struct Window {
    int32_t start;
    int32_t end;
    Limits limits;
    std::bitset<MAX_PARTS> passed{};  // the narrow parts that cannot have floor
    int shift = NARROW;

    // Calls fn(from, to) for each run of parts that can have floor, or of the others.
    template <class Fn>
    void forRuns(bool canHaveFloor, Fn&& fn) const {
      auto can = [this](int32_t doc) { return !passed[(size_t)((doc >> shift) - (start >> shift))]; };
      for (int32_t from = start, to = start; from < end; from = to) {
        do to = std::min(end, ((to >> shift) + 1) << shift);
        while (to < end && can(to) == can(from));
        if (can(from) == canHaveFloor) fn(from, to);
      }
    }
  };

  Outlook(Pricing& prices, int32_t maxDoc, double scoredShare, bool singlePlace)
      : prices(prices), maxDoc(maxDoc), scoredShare(scoredShare),
        lackingPrice(std::lerp(BEGUN, WORDS, prices.frequencyShare())), singlePlace(singlePlace) {}

  // How many matches so many documents have, going by those that were read.
  double expect(int64_t docs) const {
    return docsRead == 0 ? 0.0 : (double)docs * (double)matchesRead / (double)docsRead;
  }

  // What so many matches cost, and what those of so many documents will.
  double price(int64_t matches, int64_t lacking) const { return (double)(matches - lacking) + lackingPrice * (double)lacking; }
  double expectPrice(int64_t docs) const { return docsRead == 0 ? 0.0 : (double)docs * toPrice / (double)docsRead; }

  void addRead(int64_t docs, int64_t matches, double price) {
    docsRead += docs;
    matchesRead += matches;
    toPrice += price;
  }

  // Whether to ask which matches of a window cannot reach the floor, by their factors
  // first if there are some. All of them are read by then, so only prices can be saved.
  bool affordsCeilings(size_t words, int64_t matches, double price, bool factors) {
    double cost = (double)std::min((int64_t)words, matches) * (factors ? CODES : TEXTS);
    bool pays = scoredShare * (ceilings.saved + toPrice * SHARE) > ceilings.spent;
    if ((!pays || cost > scoredShare * price) && !TypoQuery::lookAheadForTests) return false;
    ceilings.spent += cost;
    return true;
  }
  void savedByCeilings(double price) { ceilings.saved += price; }

  // The first window that can have floor, or what is left of it from this document
  // on. It is empty if there is none, and longer if nothing was looked at. Who reads
  // documents before it nevertheless may ask again from any of them on: the floor rises.
  Window next(int32_t from, float floor) {
    from = std::max(from, passed);
    Window window = {.start = maxDoc, .end = maxDoc, .limits = prices.getHighest()};
    if (prices.lanesFrom(window.limits, floor) == 0) return window;
    for (int32_t end; from < maxDoc; passed = from = end) {
      if (from >= windows.end) look(from, floor);
      if (!looked) {
        window.start = from;
        break;
      }
      assert(from >= windows.base);
      size_t w = windows.of(from);
      end = (int32_t)std::min<int64_t>(windows.end, windows.base + ((int64_t)(w + 1) << WIDE));
      window.limits = limitsOf(wide, w);
      if (prices.lanesFrom(window.limits, floor) == 0) continue;
      window.start = from;
      window.end = end;
      break;
    }
    return window;
  }

  // Takes a closer look at a window with so many documents to read, and maybe so
  // many matches, if they are enough for it, and says whether it did. What is left
  // has lower limits.
  bool narrowDown(Window& window, double docs, double matches, float floor, GatheredMatches* gathered = nullptr) {
    uint32_t lanes = prices.lanesFrom(window.limits, floor);
    int32_t size = window.end - window.start;
    int64_t mostBlocks = (int64_t)(docs * maxDoc / size);
    size_t masks = gathered ? prices.closeMasks() : 0;
    bool fine = masks && prices.groupTerms();
    // A coarse look that saves nothing cannot spend the fine look's budget.
    if (!affords(close[fine], lanes, docs, size, mostBlocks, masks, gathered != nullptr)) {
      if (!fine || !affords(close[0], lanes, docs, size, mostBlocks, 0, gathered != nullptr)) return false;
      fine = false;
      masks = 0;
    }
    window.shift = masks && singlePlace ? WORD : NARROW;
    Windows parts = {.base = window.start >> window.shift << window.shift, .end = window.end, .shift = window.shift};
    prices.look(parts, Outline::CLOSE, lanes, mostBlocks, byLimit(narrow), masks ? gathered : nullptr, floor);
    window.limits.fill(NO_MATCH);
    for (size_t p = 0; p < parts.count(); p++) {
      Limits limits = limitsOf(narrow, p);
      if (prices.lanesFrom(limits, floor) != 0) raise(window.limits, limits);
      else window.passed[p] = true;
    }
    if (gathered) {
      window.forRuns(false, [&](int32_t from, int32_t to) { gathered->clear(from, to); });
      if (masks || SkipStats::enabled) {
        int64_t saved = (int64_t)matches - countMatchBits(gathered->bits);
        if (masks) close[fine].saved += (double)saved;
        if (SkipStats::enabled) SkipStats::typoDocsPassedOver += saved;
      }
    }
    if (!masks) close[0].saved += matches * (double)window.passed.count() / (double)parts.count();
    return true;
  }

  static void raise(Limits& limits, const Limits& by) {
    for (size_t l = 0; l < limits.size(); l++) limits[l] = std::max(limits[l], by[l]);
  }
};
