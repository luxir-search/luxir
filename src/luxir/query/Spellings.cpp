// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Spellings.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <ranges>
#include <string>
#include <tuple>
#include <vector>

#include <uni_algo/prop.h>

#include "DigitEdits.h"
#include "PhraseQuery.h"
#include "PrefixFrequency.h"
#include "PrefixPair.h"
#include "QueryStats.h"
#include "SimilarTerms.h"
#include "TermInSetQuery.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/TermHeadsCache.h"

namespace luxir {
namespace {

constexpr float FURTHER_EDIT = 0.25f;

// The written spelling comes first, even when it is nowhere. Each form in
// TypedWords has one such run of spellings in its edge.
std::span<const Spelling> spellingsOfWord(std::span<const Spelling>& edge) {
  auto next = std::ranges::find_if(edge.subspan(1), [](const Spelling& s) {
    return s.kind == Spelling::Kind::TYPED || (s.kind == Spelling::Kind::COMPLETION && !s.caretCorrection);
  });
  auto word = edge.first((size_t)(next - edge.begin()));
  edge = edge.subspan(word.size());
  return word;
}

// Hyphens, apostrophes and the point, which a word may gain or lose. In byte order.
constexpr std::array<std::string_view, 6> MARKS = {"'", "-", ".", "\u2010", "\u2011", "\u2019"};

bool digit(char c) { return c >= '0' && c <= '9'; }

bool groupedThousands(std::string_view word) {
  size_t comma = word.find(',');
  if (comma == word.npos || comma == 0 || comma > 3 || !std::ranges::all_of(word.substr(0, comma), digit)) return false;
  do {
    word.remove_prefix(comma + 1);
    comma = word.find(',');
    if (!std::ranges::all_of(word.substr(0, comma), digit) || std::min(comma, word.size()) != 3) return false;
  } while (comma != word.npos);
  return true;
}

std::string thousandsForm(std::string_view word) {
  if (word.size() <= 3 || !digit(word.front()) || !std::ranges::all_of(word, digit)) return {};
  std::string formatted;
  size_t first = (word.size() - 1) % 3 + 1;
  formatted.append(word.substr(0, first));
  for (size_t i = first; i < word.size(); i += 3) formatted.append(",").append(word.substr(i, 3));
  return formatted;
}

// Belongs to the letter before it.
bool combining(uint32_t unit) {
  if (unit < 0x300 || (unit & fuzzy_units::INVALID_UNIT)) return false;
  una::codepoint::prop p((char32_t)unit);
  return p.General_Category_Mn() || p.General_Category_Mc() || p.General_Category_Me();
}

// The word with one mark more, anywhere inside it, and without its own. Sorted.
std::vector<std::string> markedForms(std::string_view word) {
  std::vector<std::string> forms;
  std::string bare;
  for (size_t i = 0; i < word.size();) {
    size_t length = (size_t)std::max(fuzzy_units::sequenceAt(word, i), 1);
    std::string_view letter = word.substr(i, length);
    uint32_t unit;
    fuzzy_units::decode(letter, &unit);
    std::string_view before = word.substr(0, i);
    if (!TypedWords::isMark(letter, before, word.substr(i + length))) bare += letter;
    if (i > 0 && !combining(unit)) {
      for (std::string_view mark : MARKS) {
        if (!TypedWords::isMark(mark, before, word.substr(i))) continue;
        forms.push_back(std::string(before).append(mark).append(word.substr(i)));
      }
    }
    i += length;
  }
  if (!bare.empty() && bare != word) forms.push_back(std::move(bare));
  if (auto thousands = thousandsForm(word); !thousands.empty()) forms.push_back(std::move(thousands));
  std::ranges::sort(forms);
  forms.erase(std::ranges::unique(forms).begin(), forms.end());
  return forms;
}

// The word divided in two: before each letter but the first, and at each mark of
// its own, which then belongs to neither.
std::vector<std::pair<std::string_view, std::string_view>> halvesOf(std::string_view word) {
  std::vector<std::pair<std::string_view, std::string_view>> halves;
  for (size_t i = 0; i < word.size();) {
    size_t length = (size_t)std::max(fuzzy_units::sequenceAt(word, i), 1);
    std::string_view letter = word.substr(i, length);
    std::string_view before = word.substr(0, i);
    std::string_view after = word.substr(i + length);
    uint32_t unit;
    fuzzy_units::decode(letter, &unit);
    if (i > 0 && !combining(unit)) {
      halves.push_back({before, word.substr(i)});
      if (!after.empty() && TypedWords::isMark(letter, before, after)) halves.push_back({before, after});
    }
    i += length;
  }
  return halves;
}

// Two words written together, with a mark between them.
std::vector<std::string> markedJoins(const TypedWords::Word& join) {
  std::vector<std::string> forms;
  std::string_view before = join.form.substr(0, (size_t)join.mark);
  std::string_view after = join.form.substr((size_t)join.mark);
  for (std::string_view mark : MARKS) {
    if (TypedWords::isMark(mark, before, after)) forms.push_back(std::string(before).append(mark).append(after));
  }
  if (after.size() % 3 == 0) {
    if (auto thousands = thousandsForm(join.form); !thousands.empty()) forms.push_back(std::move(thousands));
  }
  return forms;
}

size_t groupsOf(const TypedWords& typed) {
  int32_t groups = 0;
  for (const auto& field : typed.fields) groups = std::max(groups, field.group + 1);
  return (size_t)groups;
}

int editsFrom(int letters, std::pair<int32_t, int32_t> lengths) {
  return letters >= lengths.second ? 2 : letters >= lengths.first ? 1 : 0;
}

// Counts the documents of a field that have a split, in a sample of those that
// have the rarer half. Their posting blocks, segment after segment, are divided
// into equal parts, and of each part the block a third into it is read. That is
// one of the sample with four times as many parts as well, so samples grow. They
// depend on nothing but the reader and the two words.
class SplitCount {
  // The rarer half in a segment that has both.
  struct Half {
    IndexReader::Segment* segment;
    const TermsEnum::PostingsState* state;
    int64_t firstBlock;
    const DecodedFieldRecord* field = nullptr;
  };

  MemPool* pool;
  Query::Weight* phrase = nullptr;
  std::vector<Half> halves;
  std::vector<int64_t> sample;  // the blocks read
  std::vector<std::pair<size_t, std::unique_ptr<DocSet>>> exactSets;
  int64_t blocks = 0;
  int64_t docs;  // that have the rarer half
  int64_t read = 0;
  int64_t found = 0;
  int64_t lastParts;    // of the largest sample
  double byChance = 0;  // documents that would have the split
  bool judged;          // found counts, whatever the largest sample has besides

  static double chance(double first, double second, double docs, const Similarity::FieldStats& field) {
    if (docs == 0 || field.sumTotalTermFreq == 0) return 0;
    const auto tokens = (double)field.sumTotalTermFreq;
    const double pairs = first * second / tokens * ((tokens - (double)field.docsWithField) / tokens);
    return -docs * std::expm1(-pairs / docs);
  }

  void open(Query::Context& context, const Spelling& split, std::string_view field) {
    phrase = &split.phrase(context, field);
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    auto* first = context.getCachedTerminfo(info, split.term, TERM_STATS | TERM_DOCS);
    auto* second = context.getCachedTerminfo(info, split.second, TERM_STATS | TERM_DOCS);
    byChance = chance((double)first->termStats.totalTermFreq, (double)second->termStats.totalTermFreq,
                      (double)std::min(first->termStats.docFreq, second->termStats.docFreq), info.fieldStats);
    docs = 0;
    for (auto& segment : context.topReader.segments()) {
      auto* rarer = first->docFreq(segment.ord) <= second->docFreq(segment.ord) ? first : second;
      if (rarer->docFreq(segment.ord) == 0 || phrase->countShortcut(segment, nullptr).maxMatches == 0) continue;
      halves.push_back({&segment, rarer->docsState((size_t)segment.ord), blocks});
      docs += rarer->docFreq(segment.ord);
      blocks += (rarer->docFreq(segment.ord) + BLOCK - 1) / BLOCK;
    }
  }

  void openPrefix(Query::Context& context, const Spelling& split, std::string_view field,
                  const PrefixFrequency& prefix) {
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    if (!judged) {
      auto* first = context.getCachedTerminfo(info, split.term, TERM_STATS);
      auto right = (double)prefix.estimate();
      byChance = chance((double)first->termStats.totalTermFreq, right,
                        std::min((double)first->termStats.docFreq, right), info.fieldStats);
    }
    docs = 0;
    auto frequencies = prefix.segments();
    for (auto& segment : context.topReader.segments()) {
      auto ord = (size_t)segment.ord;
      const auto* record = info.segInfos.at(segment);
      const auto& suffix = frequencies[ord];
      if (!record || !FieldType::hasPositions(record->flags) || suffix.upper() == 0) continue;
      TermsEnum terms(*pool, segment.postingsReader(), *record);
      if (!terms.seek(split.term)) continue;
      auto* left = pool->make<TermsEnum::PostingsState>(terms.docsState());
      halves.push_back({&segment, left, blocks, record});
      docs += left->docFreq;
      blocks += (left->docFreq + BLOCK - 1) / BLOCK;
    }
  }

  // Whether chance would have given that many documents more than were found.
  bool tooFewOf(int64_t documents) const {
    return std::sqrt((double)found + 1) + 3 < std::sqrt(byChance * ((double)documents / (double)docs));
  }

  struct BlockRanges {
    const Half* half = nullptr;
    DocsOnlyEnum* postings = nullptr;
    int32_t group = -1;
    std::array<int32_t, DocsEnumMeta::L1_PERIOD + 1> starts;

    PrefixPair::Range at(MemPool& pool, const Half& lane, int32_t block) {
      if (&lane != half) {
        half = &lane;
        group = -1;
        postings = nullptr;
      }
      if (lane.state->docFreq <= BLOCK) return {0, lane.segment->maxDoc()};
      if (postings == nullptr) postings = pool.make<DocsOnlyEnum>(*lane.state);
      if (block / DocsEnumMeta::L1_PERIOD != group) {
        group = block / DocsEnumMeta::L1_PERIOD;
        starts[0] = group == 0 ? 0 : postings->groupImpactHeader(group).baseLastDoc + 1;
        DocsEnumMeta::GroupBlockImpactScratch impacts;
        postings->visitGroupBlockImpacts(group, impacts, [&](int32_t i, int32_t lastDoc, auto&&...) {
          starts[(size_t)i + 1] = lastDoc + 1;
        });
      }
      return {starts[(size_t)(block % DocsEnumMeta::L1_PERIOD)],
              starts[(size_t)(block % DocsEnumMeta::L1_PERIOD) + 1]};
    }
  };

  // Forward only.
  void readBlocks(std::span<const int64_t> places, const Spelling& split) {
    size_t h = 0;
    PhraseQuery::Scorer* scorer = nullptr;
    BlockRanges boundaries;
    std::vector<PrefixPair::Range> ranges;
    auto readPrefix = [&] {
      if (ranges.empty()) return;
      const Half& half = halves[h];
      auto docs = PrefixPair::read(*half.segment, *half.field, split.term, split.second, ranges);
      found += docs->card();
      if ((int64_t)ranges.size() == (half.state->docFreq + BLOCK - 1) / BLOCK) {
        exactSets.emplace_back((size_t)half.segment->ord, std::move(docs));
      }
      ranges.clear();
    };
    for (int64_t place : places) {
      size_t at = h;
      while (at + 1 < halves.size() && halves[at + 1].firstBlock <= place) at++;
      const Half& half = halves[at];
      if (at != h) readPrefix();
      if (phrase && (scorer == nullptr || at != h)) scorer = (PhraseQuery::Scorer*)phrase->createScorer(*pool, *half.segment);
      h = at;
      int32_t block = (int32_t)(place - half.firstBlock);
      auto [from, to] = boundaries.at(*pool, half, block);
      read += std::min<int64_t>(half.state->docFreq - block * BLOCK, BLOCK);
      if (!phrase) ranges.push_back({from, to});
      else for (int32_t doc = from; (doc = scorer->advanceWindow(doc, to)) < to; doc++) found++;
    }
    readPrefix();
  }

  bool fits(int64_t parts) const { return docs <= parts * BLOCK; }

public:
  static constexpr int64_t BLOCK = Postings::DOCS_BLOCK_SIZE;

  // No more than docs documents have the split. The two words live as long as the
  // request. If it is to be proven, the split counts only if the largest sample does
  // not have fewer than by chance.
  SplitCount(MemPool& pool, int64_t docs, int64_t lastParts, bool proven)
      : pool(&pool), docs(docs), lastParts(lastParts), judged(!proven) {}

  std::span<int32_t> prefixUpper(Query::Context& context, const PrefixFrequency& prefix) const {
    auto upper = context.pool.make_span_zeroed<int32_t>(context.numSegments());
    auto frequencies = prefix.segments();
    for (const Half& half : halves) {
      auto ord = (size_t)half.segment->ord;
      upper[ord] = std::min(half.state->docFreq, frequencies[ord].upper());
    }
    return upper;
  }

  std::span<DocSet*> takeExact(Query::Context& context) {
    if (exactSets.empty()) return {};
    auto sets = context.pool.make_span_zeroed<DocSet*>(context.numSegments());
    for (auto& [ord, set] : exactSets) {
      sets[ord] = arenaCreate<std::unique_ptr<DocSet>>(context.arena(), std::move(set))->get();
    }
    return sets;
  }

  int64_t least() const { return judged ? found : 0; }
  int64_t chanceTestedCount() const { return found > 0 && !tooFewOf(read) ? estimate() : 0; }
  int64_t most() const { return found + docs - read; }
  // 0 if no document was seen to have it.
  int64_t estimate() const {
    return found == 0 ? 0 : std::clamp((int64_t)((double)found * (double)docs / (double)read), least(), most());
  }

  // Whether the largest sample can have all documents.
  bool countsAll() const { return fits(lastParts); }

  // Reads a block of each part, or all blocks if they fit. A later call has the
  // same number of parts, or a power of four times as many.
  void readSample(Query::Context& context, const Spelling& split, std::string_view field, int64_t parts,
                  const PrefixFrequency* prefix = nullptr) {
    if (sample.empty() && blocks == 0) {
      if (prefix) openPrefix(context, split, field, *prefix);
      else open(context, split, field);
    }
    if (blocks == 0) return;
    bool largest = parts == lastParts || fits(parts);
    if (fits(parts)) parts = blocks;
    std::vector<int64_t> larger((size_t)parts);
    for (int64_t i = 0; i < parts; i++) larger[(size_t)i] = (3 * i + 1) * blocks / (3 * parts);
    std::vector<int64_t> more;
    std::ranges::set_difference(larger, sample, std::back_inserter(more));
    readBlocks(more, split);
    sample.swap(larger);
    if (judged || docs == 0) return;
    if (largest && tooFewOf(read)) docs = read = found = 0;
    judged = largest || !tooFewOf(std::min(docs, lastParts * BLOCK));
  }
};

class Chooser {
  using Edge = Spellings::Edge;
  using Word = TypedWords::Word;
  using Kind = Word::Kind;
  using Link = TypedWords::Link;

  // One field's terms in one segment.
  struct Dictionary {
    size_t field;
    const Segment& segment;
    const DecodedFieldRecord& record;
    TermsEnum* terms;
    bool words;  // else values, which are found only as they are typed
    int32_t deletes;
  };

  struct Group {
    std::vector<Dictionary> dictionaries;
    int64_t mostDocuments = 0;  // no word has more in a field
  };

  // Counts what the searches examine, whether that is limited or not.
  struct Examined final : ScanAllowance {
    ScanAllowance* limit;
    int64_t total = 0;

    explicit Examined(ScanAllowance* limit) : limit(limit) {}

    int64_t charge(int64_t visited) override {
      total += visited;
      return limit == nullptr ? MultiTermBudget::SCAN_SLICE : limit->charge(visited);
    }
  };

  // The search for one group's form of a word.
  struct Search {
    std::string_view form;
    int always;  // edits
    int reach;
    bool protectDigits;
    SimilarPattern pattern;
    SimilarTerms found;
  };

  Query::Context& context;
  const TypedWords& typed;
  SpellingChoice* choice;
  MemPool& pool;
  MemPool readers;  // of the dictionaries
  MemPool scratch;  // for one word
  Reading allowed;
  int64_t splittable;  // a word in more documents is not
  std::vector<Group> groups;
  MultiTermBudget& budget;
  Examined examined;
  using Form = std::pair<int32_t, std::string_view>;
  struct CaretCorrections {
    std::vector<Spelling> spellings;
    // Whole-word corrections share the largest frequency of the chosen terms.
    std::vector<int64_t> docFreq;
  };
  struct Beginnings {
    std::map<Form, Spelling> typed;
    std::map<Form, CaretCorrections> corrected;
    std::vector<PrefixFrequency> frequencies;
  };
  std::optional<Beginnings> beginnings;
  bool hasDeletes;
  bool completionLimited = false;
  bool hasBeginning = false;
  bool caretSearched = false;
  bool caretSplits = false;
  bool begunSplits = false;
  bool beginsAsTyped = false;

  void noteCorrectionCut(std::string_view form, size_t candidates) const {
    if (auto* notes = context.planningContext().proofNotes) {
      if (candidates == 0) {
        notes->push_back(std::format("'{}': spelling corrections limited to {}", form, Spellings::MAX_CORRECTIONS));
      } else {
        notes->push_back(std::format("'{}': kept {} of {} spelling corrections", form, Spellings::MAX_CORRECTIONS, candidates));
      }
    }
  }

  using NoEdits = TypedWords::Rules::NoEdits;

  static bool allowsCorrections(const Word& word, TypedWords::Corrections policy) {
    return !policy.off && !word.noEdit && (policy.noEdits != NoEdits::DIGIT_WORDS || !hasDecimalDigit(word.form));
  }

  // The links inside of a word, which are none if it has one place.
  auto links(const Word& word) const {
    return typed.places.subspan((size_t)word.first, (size_t)word.places - 1) | std::views::transform(&TypedWords::Place::next);
  }

  // Whether only points divide it. Then it is looked up as if nothing did.
  bool whole(const Word& word) const {
    return std::ranges::all_of(links(word), [](Link link) { return link == Link::POINT; });
  }

  // Typed as one over a point, so it says nothing about the parts, nor they about it.
  bool overPoint(const Word& word) const {
    return word.kind != Kind::JOIN && std::ranges::contains(links(word), Link::POINT);
  }

  // Written together over a space, not a mark.
  bool closesSpace(const Word& word) const {
    return word.kind == Kind::JOIN && std::ranges::contains(links(word), Link::SPACE);
  }

  static int64_t most(std::span<const int64_t> docFreq) {
    return docFreq.empty() ? 0 : std::ranges::max(docFreq);
  }

  std::string_view copy(std::string_view term) {
    char* copied = pool.alloc(term.size());
    std::ranges::copy(term, copied);
    return {copied, term.size()};
  }

  // Copies what is chosen out of the scratch memory.
  void add(std::vector<Spelling>& spellings, Spelling s) {
    s.term = copy(s.term);
    auto docFreq = pool.make_span<int64_t>(s.docFreq.size());
    std::ranges::copy(s.docFreq, docFreq.begin());
    s.docFreq = docFreq;
    spellings.push_back(s);
  }

  Spelling spell(size_t group, std::string_view term, std::span<const int64_t> docFreq) {
    return {.term = term, .group = (int32_t)group, .count = most(docFreq), .docFreq = docFreq};
  }

  void warnLimit(std::string_view message) {
    if (context.planningContext().quiet) return;
    if (choice) choice->warnings.warnOnce("typo_tolerance_limited", message);
    else context.warn("typo_tolerance_limited", message);
  }

  void warnScanLimit(std::string_view word) {
    uncorrectedWords.fetch_add(1, std::memory_order_relaxed);
    warnLimit(std::format("'{}' is not corrected: finding its corrections exceeds a multi-term limit", word));
  }

  [[gnu::noinline]] void admitBeginnings(std::span<const Word> unfinishedTail) {
    auto& batch = beginnings.emplace();
    std::vector<int64_t*> frequenciesByPrefix;
    for (const Word& word : unfinishedTail) {
      if (!word.unfinished) continue;
      auto [entry, fresh] = batch.typed.try_emplace({word.group, word.form});
      if (!fresh) continue;
      auto frequencies = pool.make_span_zeroed<int64_t>(typed.fields.size());
      auto queries = pool.make_span_zeroed<MultiTermQuery*>(typed.fields.size());
      auto guard = scratch.rewindScopeGuard();
      // A finished neighbor can overlap these places in another analysis.
      // Preserve its exact-word statistics. The estimate is only for pricing.
      int64_t exact = lookUp((size_t)word.group, word.form, word.kind == Kind::VALUE).count;
      entry->second = {.term = word.form, .group = word.group, .kind = Spelling::Kind::COMPLETION,
                       .count = exact, .docFreq = frequencies, .prefixes = queries};
      for (size_t f = 0; f < typed.fields.size(); f++) {
        if (typed.fields[f].group != word.group) continue;
        auto& prefix = *pool.make<PrefixQuery>(typed.fields[f].name, word.form);
#ifndef NDEBUG
        if (context.logicalValidationActive()) prefix.validateLogical(context.planningContext());
#endif
        queries[f] = &prefix;
        batch.frequencies.push_back(prefix.declareFrequency(context));
        frequenciesByPrefix.push_back(&frequencies[f]);
      }
    }
    auto* before = std::exchange(context.limits.multiTermBudget, &budget);
    auto restore = scope_guard([&] { context.limits.multiTermBudget = before; });
    completionLimited = !PrefixFrequency::collect(batch.frequencies);
    if (completionLimited) {
      warnLimit("the unfinished word was searched as finished because its completions exceed a multi-term limit");
      return;
    }
    for (size_t f = 0; f < batch.frequencies.size(); f++) {
      *frequenciesByPrefix[f] = batch.frequencies[f].estimate();
    }
  }

  struct CaretTerm {
    const SimilarTerm* term;
    bool beginning;
    int distance;
  };

  using CaretChoices = std::map<Form, std::vector<CaretTerm>>;

  Search caretSearch(const Word& word, bool prefix, int64_t exact = 0) {
    auto policy = typed.corrections((size_t)word.group);
    int letters = fuzzy_units::count(word.form) - (prefix && !policy.lengths ? 1 : 0);
    int always = editsFrom(letters, policy.lengths.value_or(std::pair(5, 9)));
    int reach = policy.lengths ? always : editsFrom(letters, {4, 7});
    if (!prefix && exact > 0 && typed.rules.common > 0
        && exact > groups[(size_t)word.group].mostDocuments / typed.rules.common) reach = always;
    return {word.form, always, reach, policy.noEdits == NoEdits::DIGITS, SimilarPattern(word.form, reach, prefix),
            SimilarTerms(scratch, typed.fields.size())};
  }

  // Every whole-word match is also in reach of the prefix walk at the same
  // distance. Verify the whole reading on its terms, with its own reach.
  bool runCaretPair(Search& beginning, Search& whole, size_t group, std::string_view shorter,
                    const std::vector<std::string>& marks, int& closest) {
    if (!beginning.reach || !whole.reach) return run(beginning, group) && run(whole, group);
    int reach = std::max(beginning.reach, whole.reach);
    SimilarPattern wide(beginning.form, reach, true);
    SimilarPattern narrow(beginning.form, 1, true);
    for (Dictionary& dictionary : groups[group].dictionaries) {
      if (!dictionary.words) continue;
      // A distance-one witness settles the radius of later dictionaries
      // when nothing was typed. Even a more frequent distance-two term
      // cannot enter these choices.
      const auto& pattern = closest == 1 && reach > 1 ? narrow : wide;
      if (!visitDictionary(dictionary, pattern, beginning.protectDigits, [&](const SimilarRange& range) {
        if (range.edits == 0 || range.edits > closest) return;
        auto& terms = *dictionary.terms;
        terms.seekOrd(range.lo);
        for (int64_t ord = range.lo; ord < range.hi; ord++) {
          if (ord != range.lo) terms.nextTerm();
          auto bytes = (std::string_view)terms.term();
          if (bytes.starts_with(beginning.form)) continue;
          if (range.edits <= beginning.reach && (bytes != shorter || beginning.reach == 2)) {
            beginning.found.add(terms, {ord, ord + 1, range.edits}, dictionary.field);
            if (closest > 1 && range.edits == 1 && bytes != shorter && hasLivePosting(dictionary)) closest = 1;
          }
          if (range.edits > whole.reach) continue;
          auto edits = whole.protectDigits
              ? digitPreservingEdits(whole.pattern, bytes) : whole.pattern.edits(bytes);
          if (edits && *edits <= closest && !std::binary_search(marks.begin(), marks.end(), bytes, std::less<>{})) {
            whole.found.add(terms, {ord, ord + 1, *edits}, dictionary.field);
            if (closest > 1 && *edits == 1 && hasLivePosting(dictionary)) closest = 1;
          }
        }
      })) return false;
    }
    return true;
  }

  bool searchCaretTerms(std::span<const Word> tail, bool absent, std::deque<Search>& searches,
                       CaretChoices& choices) {
    int closest = SimilarPattern::MAX_EDITS;
    for (const Word& word : tail) {
      if (!word.unfinished || word.kind != Kind::TYPED || !whole(word)
          || !allowsCorrections(word, typed.corrections((size_t)word.group))) continue;
      auto [entry, fresh] = choices.try_emplace({word.group, word.form});
      if (!fresh) continue;
      auto shorter = word.form.substr(0, fuzzy_units::prefixBytes(word.form, fuzzy_units::count(word.form) - 1));
      size_t group = (size_t)word.group;
      int64_t exact = absent ? 0 : beginnings->typed.at(entry->first).count;
      auto& beginning = searches.emplace_back(caretSearch(word, true));
      auto& finished = searches.emplace_back(caretSearch(word, false, exact));
      auto marks = finished.reach > 0 ? markedForms(word.form) : std::vector<std::string>();
      // With a typed beginning a distance-one hit can still fail the frequency
      // test. Keep the original beginning walk and search whole terms separately.
      bool complete = absent ? runCaretPair(beginning, finished, group, shorter, marks, closest)
                             : run(beginning, group) && run(finished, group);
      if (!complete) {
        warnScanLimit(word.form);
        return false;
      }
      for (const Search* search : {&beginning, &finished}) {
        bool prefix = search == &beginning;
        for (const SimilarTerm& term : search->found.all()) {
          if (term.edits == 0 || term.term.starts_with(word.form)
              || (!prefix && std::binary_search(marks.begin(), marks.end(), term.term, std::less<>{}))) continue;
          // Losing the last letter needs two edits in the beginning reading.
          CaretTerm hit{&term, prefix, std::max(term.edits, prefix && term.term == shorter ? 2 : 0)};
          if (hit.distance > search->reach) continue;
          if (!absent && typed.rules.common > 0 && hit.distance > search->always) {
            int64_t enough = term.count() / typed.rules.common;
            if (prefix ? !PrefixFrequency::atMost(beginnings->frequencies, enough) : exact > enough) continue;
          }
          if (!hasDeletes || hasLiveCandidate(group, term.term)) entry->second.push_back(hit);
        }
      }
    }
    return true;
  }

  static int chooseCaretTerms(CaretChoices& choices) {
    int nearest = SimilarPattern::MAX_EDITS;
    for (const auto& [key, found] : choices) {
      for (const CaretTerm& hit : found) nearest = std::min(nearest, hit.distance);
    }
    for (auto& [key, found] : choices) {
      std::erase_if(found, [nearest](const CaretTerm& hit) { return hit.distance != nearest; });
      std::ranges::sort(found, [](const CaretTerm& a, const CaretTerm& b) {
        return std::tuple(-a.term->count(), a.term->term, a.beginning)
             < std::tuple(-b.term->count(), b.term->term, b.beginning);
      });
    }
    return nearest;
  }

  void admitCaretTerms(const CaretChoices& choices, int nearest, std::string_view typedForm) {
    auto& batch = *beginnings;
    std::vector<PrefixFrequency> unions;
    for (auto& [key, found] : choices) {
      auto& chosen = batch.corrected[key];
      auto& kept = chosen.spellings;
      std::vector<std::string_view> terms;
      auto& largest = chosen.docFreq;
      largest.resize(typed.fields.size());
      std::vector<bool> withBeginnings(typed.fields.size());
      size_t distinct = 0;
      std::string_view previous;
      for (const auto& hit : found) {
        if (hit.term->term != previous) {
          if (distinct == Spellings::MAX_CORRECTIONS) {
            noteCorrectionCut(key.second, 0);
            break;
          }
          distinct++;
          previous = hit.term->term;
        }
        auto s = spell((size_t)key.first, *hit.term);
        for (size_t f = 0; f < largest.size(); f++) {
          largest[f] = std::max(largest[f], s.docFreq[f]);
          if (hit.beginning && s.docFreq[f] > 0) withBeginnings[f] = true;
        }
        if (hit.beginning) {
          terms.push_back(copy(hit.term->term));
        } else {
          s.kind = Spelling::Kind::CORRECTION;
          s.from = Reading::CORRECTED;
          s.caretCorrection = true;
          s.edits = nearest;
          add(kept, s);
        }
      }
      if (terms.empty()) continue;
      std::ranges::sort(terms);
      auto names = pool.copy_span(std::span(terms));
      auto sources = pool.make_span_zeroed<MultiTermQuery*>(typed.fields.size());
      auto frequency = pool.make_span_zeroed<int64_t>(typed.fields.size());
      const auto& written = batch.typed.at(key);
      for (size_t f = 0; f < typed.fields.size(); f++) {
        if (!withBeginnings[f]) continue;
        auto& set = *pool.make<TermInSetQuery>(typed.fields[f].name, names);
#ifndef NDEBUG
        if (context.logicalValidationActive()) set.validateLogical(context.planningContext());
#endif
        sources[f] = &set;
        unions.push_back(set.declareFrequency(context));
        frequency[f] = written.docFreq[f] > 0 ? written.docFreq[f] : largest[f];
      }
      kept.push_back({.term = key.second, .group = key.first, .kind = Spelling::Kind::COMPLETION,
                      .from = Reading::CORRECTED, .caretCorrection = true, .edits = nearest,
                      .docFreq = frequency, .prefixes = sources});
    }
    auto* before = std::exchange(context.limits.multiTermBudget, &budget);
    auto restore = scope_guard([&] { context.limits.multiTermBudget = before; });
    if (!PrefixFrequency::collect(unions)) {
      batch.corrected.clear();
      warnScanLimit(typedForm);
      return;
    }
  }

  // The two readings compete before either term set becomes a query.
  void correctBeginnings(std::span<const Word> tail, bool absent) {
    if (!absent && typed.rules.loosest != Reading::CORRECTED) return;
    caretSearched = true;
    auto release = scratch.rewindScopeGuard();
    CaretChoices choices;
    std::deque<Search> searches;
    if (!searchCaretTerms(tail, absent, searches, choices)) return;
    int nearest = chooseCaretTerms(choices);
    admitCaretTerms(choices, nearest, tail.front().form);
  }

  bool hasLivePosting(Dictionary& dictionary) {
    return dictionary.deletes == 0
        || context.hasLivePosting(dictionary.segment, dictionary.record, *dictionary.terms, dictionary.deletes);
  }

  bool hasLiveCandidate(size_t group, std::string_view term) {
    for (auto& d : groups[group].dictionaries) {
      if (d.words && d.terms->seek(term) && hasLivePosting(d)) return true;
    }
    return false;
  }

  Spelling lookUp(size_t group, std::string_view term, bool typed) {
    auto docFreq = scratch.make_span_zeroed<int64_t>(this->typed.fields.size());
    bool live = false;
    for (Dictionary& d : groups[group].dictionaries) {
      if (!(d.words || typed) || !d.terms->seek(term)) continue;
      docFreq[d.field] += d.terms->docFreq();
      if (hasDeletes && !live) live = hasLivePosting(d);
    }
    auto result = spell(group, term, docFreq);
    if (hasDeletes && !live) result.count = 0;
    return result;
  }

  // Splits compare by the documents of the field that has them in most, and the
  // leftmost of equals is the greatest.
  using Rank = std::pair<int64_t, int64_t>;

  // A division of a word into two, and what is known of its documents by field.
  struct Split {
    int64_t order;  // falls from left to right
    Spelling spelling;
    std::vector<std::pair<size_t, SplitCount>> counts;
    std::vector<PrefixFrequency> prefixes = {};

    Rank rank(int64_t (SplitCount::*count)() const) const {
      int64_t largest = 0;
      for (const auto& [field, of] : counts) largest = std::max(largest, (of.*count)());
      return {largest, order};
    }
    Rank least() const { return rank(&SplitCount::least); }
    Rank most() const { return rank(&SplitCount::most); }
    Rank estimate() const { return rank(&SplitCount::estimate); }
  };

  // The division that most documents have as two words next to each other. Fewer
  // than have the word itself are not enough, and of a word that is somewhere, fewer
  // than chance gives. Samples grow until that is certain, which it mostly is soon,
  // and is at the end if they have all documents with the rarer halves. If not, what
  // they let expect decides.
  int64_t addSplit(size_t group, std::string_view word, int64_t present, Reading from,
                std::vector<Spelling>& spellings, bool begun = false) {
    static constexpr int64_t FEW = 16;  // too few to estimate a frequency from
    // What a split has to reach. Rises to what is certain of the best one.
    Rank enough{std::max<int64_t>(present, 1), std::numeric_limits<int64_t>::min()};
    const int64_t first = std::max<int64_t>(typed.rules.splitSample / SplitCount::BLOCK / 16, 1);
    const int64_t last = 16 * first;
    std::vector<Split> splits;
    std::string_view kept = copy(word);
    for (auto [before, behind] : halvesOf(kept)) {
      Reading splitFrom = from;
      if (digit(before.back()) && digit(behind.front()) && TypedWords::isMark(",", before, behind)) {
        splitFrom = std::max(from, Reading::SPACING);
      }
      if (splitFrom > allowed) continue;
      Spelling left = lookUp(group, before, false);
      if (left.count < enough.first) continue;
      if (begun && fuzzy_units::count(behind) < 2) continue;
      Split split{.order = -(int64_t)splits.size(),
                  .spelling = {.term = before, .second = behind, .group = (int32_t)group,
                               .kind = Spelling::Kind::SPLIT, .from = splitFrom}, .counts = {}};
      if (begun) {
        for (size_t f = 0; f < left.docFreq.size(); f++) {
          if (left.docFreq[f] == 0) continue;
          auto* prefix = pool.make<PrefixQuery>(typed.fields[f].name, behind);
#ifndef NDEBUG
          if (context.logicalValidationActive()) prefix->validateLogical(context.planningContext());
#endif
          split.prefixes.push_back(prefix->declareFrequency(context));
          split.counts.push_back({f, SplitCount(scratch, left.docFreq[f], last, beginsAsTyped)});
        }
        if (split.prefixes.empty()) continue;
        if (!PrefixFrequency::collect(split.prefixes)) {
          warnLimit("an unfinished split was skipped because its completions exceed a multi-term limit");
          continue;
        }
      } else {
        Spelling right = lookUp(group, behind, false);
        if (right.count == 0) continue;
        for (size_t f = 0; f < left.docFreq.size(); f++) {
          int64_t docs = std::min(left.docFreq[f], right.docFreq[f]);
          if (docs > 0) split.counts.push_back({f, SplitCount(scratch, docs, last, present > 0)});
        }
      }
      if (!split.counts.empty()) splits.push_back(std::move(split));
    }

    for (int64_t parts = first; parts <= last; parts *= 4) {
      std::erase_if(splits, [&](const Split& split) { return split.most() < enough; });
      if (splits.empty()) return 0;
      bool certain = splits.size() == 1 && splits[0].least() >= enough;
      // What is read of the greatest ones may be enough to leave out the others.
      std::ranges::sort(splits, std::ranges::greater(), &Split::most);
      for (Split& split : splits) {
        if (split.most() < enough) continue;
        for (size_t i = 0; i < split.counts.size(); i++) {
          auto& [f, count] = split.counts[i];
          if (certain && count.least() >= FEW && !count.countsAll()) continue;
          count.readSample(context, split.spelling, typed.fields[f].name, parts, begun ? &split.prefixes[i] : nullptr);
        }
        enough = std::max(enough, split.least());
      }
    }
    Split& best = *std::ranges::max_element(splits, {}, &Split::estimate);
    if (best.estimate() < enough) return 0;

    auto docFreq = scratch.make_span_zeroed<int64_t>(typed.fields.size());
    auto unseen = pool.make_span_zeroed<bool>(typed.fields.size());
    int64_t verified = 0;
    for (const auto& [f, count] : best.counts) {
      if (best.spelling.from == Reading::TYPED) verified = std::max(verified, count.chanceTestedCount());
      docFreq[f] = count.estimate();
      unseen[f] = count.least() == 0 && count.most() > 0;
    }
    best.spelling.docFreq = docFreq;
    best.spelling.unseen = unseen;
    best.spelling.count = most(docFreq);
    if (begun) {
      if (beginsAsTyped && !PrefixFrequency::atMost(beginnings->frequencies, best.spelling.count)) return 0;
      auto choices = pool.make_span_zeroed<BegunSplit>(typed.fields.size());
      for (size_t i = 0; i < best.counts.size(); i++) {
        auto f = best.counts[i].first;
        if (best.spelling.in(f) == Spelling::Presence::ABSENT) continue;
        auto& count = best.counts[i].second;
        choices[f] = {count.prefixUpper(context, best.prefixes[i]), count.takeExact(context)};
      }
      best.spelling.begun = choices;
    }
    add(spellings, best.spelling);
    return verified;
  }

  Spelling spell(size_t group, const SimilarTerm& found) {
    auto docFreq = scratch.make_span<int64_t>(found.stats.size());
    std::ranges::transform(found.stats, docFreq.begin(), &Similarity::TermStats::docFreq);
    return spell(group, found.term, docFreq);
  }

  template<class Visit>
  bool visitDictionary(Dictionary& d, const SimilarPattern& pattern, bool protectDigits, Visit&& visit) {
    auto table = context.termHeads().find(context.topReader, d.segment, d.record, *d.terms, pattern);
    if (!protectDigits) {
      return visitSimilar(scratch, *d.terms, table.get(), pattern, &examined, std::forward<Visit>(visit));
    }
    // The usual walk is a superset. Check terms before accumulating choices,
    // and pass on their legal distance for ranking and the caret's early cut.
    auto& terms = *d.terms;
    bool typedDigit = hasDecimalDigit(pattern.getText());
    return visitSimilar(scratch, terms, table.get(), pattern, &examined, [&](const SimilarRange& range) {
      if (range.edits == 0) {
        visit(range);
        return;
      }
      terms.seekOrd(range.lo);
      for (auto ord = range.lo; ord < range.hi; ++ord) {
        if (ord != range.lo) terms.nextTerm();
        auto bytes = (std::string_view)terms.term();
        auto edits = typedDigit || hasDecimalDigit(bytes)
            ? digitPreservingEdits(pattern, bytes) : std::optional(range.edits);
        if (edits) {
          visit(SimilarRange{ord, ord + 1, *edits});
        }
      }
    });
  }

  // Finds all terms within reach, or returns false.
  bool run(Search& search, size_t group) {
    if (search.reach == 0) return true;
    for (Dictionary& d : groups[group].dictionaries) {
      if (!d.words) continue;
      if (!visitDictionary(d, search.pattern, search.protectDigits, [&](const SimilarRange& range) {
            search.found.add(*d.terms, range, d.field);
          })) {
        return false;
      }
    }
    return true;
  }

  void addMarks(const Search& search, size_t group, const std::vector<std::string>& forms, Reading from,
                std::vector<Spelling>& spellings) {
    bool fromThousands = groupedThousands(search.form);
    for (const std::string& form : forms) {
      // Most forms are one edit away, so a search has already met them.
      const SimilarTerm* near = search.found.find(form);
      if (near == nullptr && search.reach > 0 && !search.protectDigits
          && search.pattern.edits(form)) continue;
      Spelling s = near != nullptr ? spell(group, *near) : lookUp(group, form, false);
      if (s.count == 0 || (hasDeletes && near != nullptr && !hasLiveCandidate(group, form))) continue;
      s.kind = Spelling::Kind::MARK;
      s.from = fromThousands || groupedThousands(form) ? std::max(from, Reading::SPACING) : from;
      if (s.from <= allowed) add(spellings, s);
    }
  }

  // The best ones. What is typed, or differs only by a mark, is not one as well.
  void addCorrections(Search& search, size_t group,
                      std::span<const Spelling> marked,  // Aliases spellings. Read it before appending.
                      Reading from, int64_t commonCount, std::span<int64_t> correctionDocFreq, Edge& edge,
                      std::vector<Spelling>& spellings) {
    search.found.removeIf([&](const SimilarTerm& term) {
      return term.edits == 0 || (term.edits > search.always && term.count() < commonCount)
          || std::ranges::binary_search(marked, term.term, {}, &Spelling::term)
          || (hasDeletes && !hasLiveCandidate(group, term.term));
    });
    auto before = edge.candidates;
    edge.candidates += (int64_t)search.found.all().size();
    if (edge.candidates - before > (int64_t)Spellings::MAX_CORRECTIONS) {
      noteCorrectionCut(search.form, (size_t)(edge.candidates - before));
    }
    for (const SimilarTerm& term : search.found.best(Spellings::MAX_CORRECTIONS)) {
      Spelling s = spell(group, term);
      s.kind = Spelling::Kind::CORRECTION;
      s.from = from;
      s.edits = term.edits;
      for (size_t f = 0; f < s.docFreq.size(); f++) {
        correctionDocFreq[f] = std::max(correctionDocFreq[f], s.docFreq[f]);
      }
      add(spellings, s);
    }
  }

public:
  Chooser(Query::Context& context, const TypedWords& typed, SpellingChoice* choice)
      : context(context), typed(typed), choice(choice), pool(context.pool),
        allowed(typed.rules.loosest),
        splittable(std::max(typed.rules.splitCount, (int64_t)context.topReader.maxDoc() / typed.rules.splitShare)),
        groups(groupsOf(typed)),
        budget(choice ? choice->budget : context.multiTermBudget()),
        examined(budget.scanAllowance()),
        hasDeletes(context.topReader.liveDocs() != context.topReader.maxDoc()) {
    for (size_t f = 0; f < typed.fields.size(); f++) {
      CachedFieldInfo* info = context.getCachedFieldInfo(typed.fields[f].name);
      if (info == nullptr) continue;
      auto type = info->segInfos.type();
      if (type != FieldType::TEXT && type != FieldType::STRING && type != FieldType::ID) continue;
      context.bindDictionaries(*info);
      Group& group = groups[(size_t)typed.fields[f].group];
      bool words = type == FieldType::TEXT;
      if (words) group.mostDocuments = std::max(group.mostDocuments, info->fieldStats.docsWithField);
      for (auto& segment : context.topReader.segments()) {
        const DecodedFieldRecord* record = info->segInfos.at(segment);
        if (record == nullptr) continue;
        group.dictionaries.push_back({f, segment, *record, readers.make<TermsEnum>(readers, segment.postingsReader(), *record), words, hasDeletes ? segment.numDeletes() : 0});
      }
    }
  }

  // What the words over the same places have. present is how many documents have
  // one of the typed places, by whatever word that says something about these.
  Edge edge(std::span<const Word* const> words, int64_t present, const Edge* earlier) {
    auto guard = scratch.rewindScopeGuard();
    Edge edge{.first = words[0]->first, .places = words[0]->places};
    // A word that is nowhere is replaced for free.
    bool free = present == 0 && typed.rules.replaceMissing;
    Reading spaced = free ? Reading::TYPED : Reading::SPACING;
    Reading corrected = free ? Reading::TYPED : Reading::CORRECTED;
    int64_t commonCount = typed.rules.common * present;
    auto kept = earlier ? earlier->spellings : std::span<const Spelling>();
    // The earlier choice already tried every correction of a free word. An
    // empty choice includes searches that ended at the allowance.
    bool correctionsKnown = earlier && free;

    std::vector<Search> searches;
    bool complete = true;
    for (const Word* word : words.first(correctionsKnown ? 0 : words.size())) {
      int always = 0;
      int reach = 0;
      auto policy = typed.corrections((size_t)word->group);
      if (word->kind == Kind::TYPED && (!word->unfinished || completionLimited) && whole(*word)
          && corrected <= allowed && allowsCorrections(*word, policy)) {
        int letters = fuzzy_units::count(word->form);
        always = editsFrom(letters, policy.lengths.value_or(std::pair(5, 9)));
        int ifCommon = policy.lengths ? always : editsFrom(letters, {4, 7});
        // Do not look for what cannot be frequent enough.
        reach = commonCount > groups[(size_t)word->group].mostDocuments ? always : ifCommon;
      }
      searches.push_back({word->form, always, reach, policy.noEdits == NoEdits::DIGITS, SimilarPattern(word->form, reach),
                          SimilarTerms(scratch, typed.fields.size())});
      if (!earlier || reach > 0) complete = complete && run(searches.back(), (size_t)word->group);
    }
    if (!complete) {
      for (Search& search : searches) {
        search.found.clear();
        search.reach = 0;
      }
      uncorrectedWords.fetch_add(1, std::memory_order_relaxed);
      auto message = std::format("'{}' is not corrected: finding its corrections takes more dictionary terms than the {} "
                                 "that one request may examine", words[0]->form, budget.getLimits().maxTermsExamined);
      warnLimit(message);
    }

    std::span<int64_t> correctionDocFreq;
    if (!correctionsKnown) correctionDocFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
    std::vector<Spelling> spellings;
    struct FreeSplit {
      size_t at;
      int64_t proven;
      bool atCaret;
    };
    std::vector<FreeSplit> freeSplits;
    int64_t nearestCaretCount = 0;
    for (size_t i = 0; i < words.size(); i++) {
      const Word& word = *words[i];
      size_t group = (size_t)word.group;
      auto known = earlier ? spellingsOfWord(kept) : std::span<const Spelling>();
      bool completes = word.unfinished && !completionLimited;
      Spelling written = earlier ? known.front() : completes ? beginnings->typed.at({word.group, word.form})
          : lookUp(group, word.form, word.kind == Kind::VALUE);
      edge.count = std::max(edge.count, written.count);
      if (earlier) {
        spellings.insert(spellings.end(), known.begin(), known.end());
      } else {
        written.from = closesSpace(word) ? Reading::SPACING : Reading::TYPED;
        add(spellings, written);
      }
      if (completes && beginnings) {
        auto corrections = beginnings->corrected.find({word.group, word.form});
        if (corrections != beginnings->corrected.end()) {
          const auto& chosen = corrections->second;
          spellings.insert(spellings.end(), chosen.spellings.begin(), chosen.spellings.end());
          nearestCaretCount = std::max(nearestCaretCount, most(chosen.docFreq));
          if ((free && !beginsAsTyped) ||
              std::ranges::contains(chosen.spellings, Spelling::Kind::CORRECTION, &Spelling::kind)) {
            if (correctionDocFreq.empty()) {
              correctionDocFreq = pool.make_span<int64_t>(typed.fields.size());
              std::ranges::copy(earlier->correctionDocFreq, correctionDocFreq.begin());
            }
            for (size_t f = 0; f < chosen.docFreq.size(); f++) {
              correctionDocFreq[f] = std::max(correctionDocFreq[f], chosen.docFreq[f]);
            }
          }
        }
      }
      if (completes && word.kind == Kind::TYPED && whole(word) && caretSplits) {
        if (present <= splittable) {
          Reading from = beginsAsTyped ? Reading::SPACING : spaced;
          size_t at = spellings.size();
          int64_t proven = addSplit(group, word.form, present, from, spellings);
          if (spellings.size() != at && spellings[at].from == Reading::TYPED) freeSplits.push_back({at, proven, true});
        }
        if (begunSplits) {
          size_t at = spellings.size();
          addSplit(group, word.form, 0, Reading::SPACING, spellings, true);
          if (free && !beginsAsTyped && spellings.size() != at) spellings[at].priceWithCorrections = true;
        }
      }
      if (correctionsKnown || completes || word.kind == Kind::VALUE) continue;
      if (word.kind == Kind::JOIN) {
        if (!earlier && word.mark > 0 && written.from <= allowed) {
          addMarks(searches[i], group, markedJoins(word), written.from, spellings);
        }
        continue;
      }
      for (size_t f = 0; f < typed.fields.size(); f++) {
        correctionDocFreq[f] = std::max(correctionDocFreq[f], written.docFreq[f]);
      }
      size_t marks = spellings.size();
      if (earlier) {
        // The retained marks are the ones that are somewhere in these fields.
        marks -= (size_t)std::ranges::count(known, Spelling::Kind::MARK, &Spelling::kind);
      } else if (spaced <= allowed) {
        if (whole(word) && present <= splittable) {
          size_t at = spellings.size();
          int64_t proven = addSplit(group, word.form, present, spaced, spellings);
          if (spellings.size() != at && spellings[at].from == Reading::TYPED) freeSplits.push_back({at, proven, false});
        }
        marks = spellings.size();
        addMarks(searches[i], group, markedForms(word.form), spaced, spellings);
      }
      if (!earlier || searches[i].reach > 0) {
        addCorrections(searches[i], group, std::span(spellings).subspan(marks), corrected, commonCount,
                       correctionDocFreq, edge, spellings);
      }
    }

    int64_t nearestCount = 0;
    if (correctionsKnown) {
      edge.candidates = earlier->candidates;
      edge.correctionDocFreq = correctionDocFreq.empty() ? earlier->correctionDocFreq : correctionDocFreq;
    } else {
      int nearest = SimilarPattern::MAX_EDITS;
      for (const Spelling& s : spellings) {
        if (s.caretCorrection || s.kind != Spelling::Kind::CORRECTION) continue;
        if (s.edits < nearest) {
          nearest = s.edits;
          nearestCount = 0;
        }
        if (s.edits == nearest) nearestCount = std::max(nearestCount, s.count);
      }
      for (Spelling& s : spellings) {
        if (s.caretCorrection) {
          // Corrections reused from an absent beginning in the first step.
          if (!beginnings) {
            for (size_t f = 0; f < s.docFreq.size(); f++) {
              correctionDocFreq[f] = std::max(correctionDocFreq[f], s.docFreq[f]);
            }
          }
        } else {
          for (int e = nearest; e < s.edits; e++) s.discount *= FURTHER_EDIT;
        }
      }
      edge.correctionDocFreq = correctionDocFreq;
    }
    for (auto [at, proven, atCaret] : freeSplits) {
      if (proven > (atCaret ? nearestCaretCount : nearestCount)) continue;
      auto& split = spellings[at];
      split.from = Reading::SPACING;
      split.priceWithCorrections = true;
    }
    if (allowed == Reading::TYPED) {
      std::erase_if(spellings, [](const Spelling& s) { return s.priceWithCorrections; });
    }
    edge.spellings = pool.copy_span(std::span(spellings));
    return edge;
  }

  const Spellings& all(const Spellings* earlier) {
    bool canCorrect = typed.rules.correctAbsentCaret || typed.rules.loosest == Reading::CORRECTED;
    if (earlier) {
      completionLimited = earlier->completionLimited;
      hasBeginning = earlier->hasBeginning;
      caretSearched = earlier->caretSearched;
    }
    if ((!earlier || (hasBeginning && canCorrect && !caretSearched)) && !completionLimited) {
      if (auto first = std::ranges::find(typed.words, true, &Word::unfinished); first != typed.words.end()) {
        hasBeginning = true;
        auto tail = std::span(first, typed.words.end());
        admitBeginnings(tail);
        if (!completionLimited && (canCorrect || typed.rules.loosest >= Reading::SPACING)) {
          beginsAsTyped = hasDeletes ? PrefixFrequency::hasLiveMatch(beginnings->frequencies)
                                     : !PrefixFrequency::atMost(beginnings->frequencies, 0);
          if (canCorrect) correctBeginnings(tail, !beginsAsTyped);
          caretSplits = typed.rules.loosest >= Reading::SPACING
              && (!beginsAsTyped || typed.rules.loosest == Reading::CORRECTED);
          begunSplits = caretSplits && PrefixFrequency::atMost(beginnings->frequencies, splittable);
        }
        if (earlier) completionLimited = earlier->completionLimited;
      }
    }
    std::vector<const Word*> words;
    for (const Word& word : typed.words) {
      if (closesSpace(word) && typed.rules.loosest == Reading::TYPED) continue;
      words.push_back(&word);
    }
    auto placesOf = [&](const Word* word) { return std::tuple(word->end(), word->places, overPoint(*word)); };
    std::ranges::stable_sort(words, {}, [&](const Word* word) { return std::pair(placesOf(word), word->group); });
    auto byEdge = words | std::views::chunk_by([&](auto* a, auto* b) { return placesOf(a) == placesOf(b); });

    // How many documents have what was typed at a place, in one word or in one
    // that covers its neighbors too: the second number is for words over a point.
    std::vector<std::array<int64_t, 2>> present(typed.places.size());
    auto countAt = [&](const Word& word, int32_t p) -> int64_t& { return present[(size_t)p][overPoint(word)]; };
    auto record = [&](const Word& word, int64_t count) {
      for (int32_t p = word.first; p < word.end(); p++) countAt(word, p) = std::max(countAt(word, p), count);
    };
    if (earlier) {
      size_t at = 0;
      for (auto same : byEdge) {
        const Edge& before = earlier->edges[at++];
        assert(before.first == same.front()->first && before.places == same.front()->places);
        auto kept = before.spellings;
        for (const Word* word : same) {
          int64_t count = spellingsOfWord(kept).front().count;
          if (word->kind != Kind::JOIN) record(*word, count);
        }
      }
    } else {
      for (const Word* word : words) {
        if (word->kind == Kind::JOIN) continue;
        auto guard = scratch.rewindScopeGuard();
        record(*word, lookUp((size_t)word->group, word->form, word->kind == Kind::VALUE).count);
      }
    }

    // What is typed twice is looked for once: what may be examined could be used up
    // the second time, and a word then corrected in one place only.
    std::map<std::tuple<std::vector<Word>, std::vector<Link>, int64_t>, size_t> chosen;
    std::vector<Edge> edges;
    for (auto same : byEdge) {
      const Word& one = *same.front();
      int64_t count = 0;
      for (int32_t p = one.first; p < one.end(); p++) count = std::max(count, countAt(one, p));
      std::vector<Word> anywhere;
      for (const Word* word : same) {
        anywhere.push_back(*word);
        anywhere.back().first = 0;
      }
      auto [before, fresh] = chosen.try_emplace(
          {std::move(anywhere), std::ranges::to<std::vector>(links(one)), count}, edges.size());
      const Edge* kept = earlier ? &earlier->edges[edges.size()] : nullptr;
      edges.push_back(fresh ? edge(std::span(same), count, kept) : edges[before->second]);
      edges.back().first = one.first;
    }
    if (SkipStats::enabled) SkipStats::typoTermsExamined += examined.total;
    return *pool.make<Spellings>(Spellings{.edges = pool.copy_span(std::span(edges)), .completionLimited = completionLimited,
                                           .hasBeginning = hasBeginning, .caretSearched = caretSearched});
  }
};

} // namespace

bool TypedWords::isMark(std::string_view between, std::string_view before, std::string_view after) {
  if (between == ",") {
    if (before.empty() || after.empty() || !digit(before.back()) || !digit(after.front())) return false;
    constexpr std::string_view numeric = "0123456789,";
    size_t left = before.find_last_not_of(numeric);
    size_t right = after.find_first_not_of(numeric);
    return groupedThousands(std::string(before.substr(left == before.npos ? 0 : left + 1)).append(",").append(after.substr(0, right)));
  }
  return std::ranges::binary_search(MARKS, between)
      && !(between == "." && !before.empty() && digit(before.back()) && !after.empty() && digit(after.front()));
}

Query::Weight& Spelling::phrase(Query::Context& context, std::string_view field) const {
  static constexpr int32_t POSITIONS[] = {0, 1};
  auto terms = context.pool.make_span<std::string_view>(2);
  terms[0] = term;
  terms[1] = second;
  auto& phrase = *context.pool.make<PhraseQuery>(field, terms, std::span(POSITIONS));
#ifndef NDEBUG
  if (context.logicalValidationActive()) phrase.validateLogical(context.planningContext());
#endif
  return *phrase.createWeight(context, 0);
}

bool SpellingChoice::isFor(const TypedWords& words) const {
  if (!typed) return false;
  TypedWords before = *typed;
  before.rules.loosest = words.rules.loosest;
  before.rules.correctAbsentCaret = words.rules.correctAbsentCaret;
  return before.rules == words.rules && std::ranges::equal(before.groupCorrections, words.groupCorrections)
      && std::ranges::equal(before.fields, words.fields) && std::ranges::equal(before.words, words.words)
      && std::ranges::equal(before.places, words.places, [](const auto& a, const auto& b) {
        return a.next == b.next && a.caret == b.caret;
      });
}

const Spellings& Spellings::choose(Query::Context& context, const TypedWords& typed, SpellingChoice* choice) {
  const Spellings* earlier = nullptr;
  if (choice && choice->isFor(typed)) {
    assert(choice->reader == &context.topReader);
    Reading loosest = choice->typed->rules.loosest;
    if (loosest == typed.rules.loosest && choice->typed->rules.correctAbsentCaret == typed.rules.correctAbsentCaret) {
      return *choice->spellings;
    }
    if (loosest == Reading::SPACING && typed.rules.loosest == Reading::CORRECTED) earlier = choice->spellings;
  }
  bool unfinished = std::ranges::any_of(typed.words, &TypedWords::Word::unfinished);
  const auto& result = Chooser(unfinished ? context.wholeReader() : context, typed, choice).all(earlier);
  if (choice) {
    choice->typed = &typed;
    choice->spellings = &result;
    choice->reader = &context.topReader;
  }
  return result;
}

} // namespace luxir
