// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Spellings.h"

#include <algorithm>
#include <array>
#include <cmath>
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

#include "PhraseQuery.h"
#include "QueryStats.h"
#include "SimilarTerms.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/TermHeadsCache.h"

namespace luxir {
namespace {

constexpr uint8_t bit(Reading reading) { return (uint8_t)(1 << (int)reading); }
constexpr uint8_t ALL = bit(Reading::TYPED) | bit(Reading::SPACING) | bit(Reading::CORRECTED);
constexpr uint8_t SPACED = bit(Reading::SPACING) | bit(Reading::CORRECTED);

constexpr float FURTHER_EDIT = 0.25f;

// The written spelling comes first, even when it is nowhere. Each form in
// TypedWords has one such run of spellings in its edge.
std::span<const Spelling> spellingsOfWord(std::span<const Spelling>& edge) {
  auto next = std::ranges::find(edge.subspan(1), Spelling::Kind::TYPED, &Spelling::kind);
  auto word = edge.first((size_t)(next - edge.begin()));
  edge = edge.subspan(word.size());
  return word;
}

// Hyphens, apostrophes and the point, which a word may gain or lose. In byte order.
constexpr std::array<std::string_view, 6> MARKS = {"'", "-", ".", "\u2010", "\u2011", "\u2019"};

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
  };

  MemPool* pool;
  Query::Weight* phrase = nullptr;
  std::vector<Half> halves;
  std::vector<int64_t> sample;  // the blocks read
  int64_t blocks = 0;
  int64_t docs;  // that have the rarer half
  int64_t read = 0;
  int64_t found = 0;
  int64_t lastParts;    // of the largest sample
  double byChance = 0;  // documents that would have the split
  bool judged;          // found counts, whatever the largest sample has besides

  void open(Query::Context& context, const Spelling& split, std::string_view field) {
    phrase = &split.phrase(context, field);
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    auto* first = context.getCachedTerminfo(info, split.term, TERM_STATS | TERM_DOCS);
    auto* second = context.getCachedTerminfo(info, split.second, TERM_STATS | TERM_DOCS);
    docs = 0;
    for (auto& segment : context.topReader.segments()) {
      auto* rarer = first->docFreq(segment.ord) <= second->docFreq(segment.ord) ? first : second;
      if (rarer->docFreq(segment.ord) == 0 || phrase->countShortcut(segment, nullptr).maxMatches == 0) continue;
      halves.push_back({&segment, rarer->docsState((size_t)segment.ord), blocks});
      const auto& totals = info.segInfos.at(segment)->indexedTotals();
      double words = (double)totals.sumTotalTermFreq;
      double pairs = (double)first->statsState((size_t)segment.ord)->totalTermFreq
          * (double)second->statsState((size_t)segment.ord)->totalTermFreq / words
          * ((words - (double)info.segInfos.at(segment)->docsWithField) / words);
      byChance += rarer->docFreq(segment.ord) * -std::expm1(-pairs / rarer->docFreq(segment.ord));
      docs += rarer->docFreq(segment.ord);
      blocks += (rarer->docFreq(segment.ord) + BLOCK - 1) / BLOCK;
    }
  }

  // Whether chance would have given that many documents more than were found.
  bool tooFewOf(int64_t documents) const {
    return std::sqrt((double)found + 1) + 3 < std::sqrt(byChance * ((double)documents / (double)docs));
  }

  // Forward only.
  void readBlocks(std::span<const int64_t> places) {
    size_t h = 0;
    PhraseQuery::Scorer* scorer = nullptr;
    DocsOnlyEnum* postings = nullptr;
    int32_t group = -1;
    std::array<int32_t, DocsEnumMeta::L1_PERIOD + 1> starts;  // of the blocks of the group
    for (int64_t place : places) {
      size_t at = h;
      while (at + 1 < halves.size() && halves[at + 1].firstBlock <= place) at++;
      const Half& half = halves[at];
      if (scorer == nullptr || at != h) {
        h = at;
        scorer = (PhraseQuery::Scorer*)phrase->createScorer(*pool, *half.segment);
        postings = nullptr;
        group = -1;
      }
      int32_t block = (int32_t)(place - half.firstBlock);
      int32_t from = 0;
      int32_t to = half.segment->maxDoc();
      if (half.state->docFreq > BLOCK) {
        if (postings == nullptr) postings = pool->make<DocsOnlyEnum>(*half.state);
        if (block / DocsEnumMeta::L1_PERIOD != group) {
          group = block / DocsEnumMeta::L1_PERIOD;
          starts[0] = group == 0 ? 0 : postings->groupImpactHeader(group).baseLastDoc + 1;
          DocsEnumMeta::GroupBlockImpactScratch impacts;
          postings->visitGroupBlockImpacts(group, impacts, [&](int32_t i, int32_t lastDoc, auto&&...) {
            starts[(size_t)i + 1] = lastDoc + 1;
          });
        }
        from = starts[(size_t)(block % DocsEnumMeta::L1_PERIOD)];
        to = starts[(size_t)(block % DocsEnumMeta::L1_PERIOD) + 1];
      }
      read += std::min<int64_t>(half.state->docFreq - block * BLOCK, BLOCK);
      for (int32_t doc = from; (doc = scorer->advanceWindow(doc, to)) < to; doc++) found++;
    }
  }

  bool fits(int64_t parts) const { return docs <= parts * BLOCK; }

public:
  static constexpr int64_t BLOCK = Postings::DOCS_BLOCK_SIZE;

  // No more than docs documents have the split. The two words live as long as the
  // request. If it is to be proven, the split counts only if the largest sample does
  // not have fewer than by chance.
  SplitCount(MemPool& pool, int64_t docs, int64_t lastParts, bool proven)
      : pool(&pool), docs(docs), lastParts(lastParts), judged(!proven) {}

  int64_t least() const { return judged ? found : 0; }
  int64_t most() const { return found + docs - read; }
  // 0 if no document was seen to have it.
  int64_t estimate() const {
    return found == 0 ? 0 : std::clamp((int64_t)((double)found * (double)docs / (double)read), least(), most());
  }

  // Whether the largest sample can have all documents.
  bool countsAll() const { return fits(lastParts); }

  // Reads a block of each part, or all blocks if they fit. A later call has the
  // same number of parts, or a power of four times as many.
  void readSample(Query::Context& context, const Spelling& split, std::string_view field, int64_t parts) {
    if (phrase == nullptr) open(context, split, field);
    bool largest = parts == lastParts || fits(parts);
    if (fits(parts)) parts = blocks;
    std::vector<int64_t> larger((size_t)parts);
    for (int64_t i = 0; i < parts; i++) larger[(size_t)i] = (3 * i + 1) * blocks / (3 * parts);
    std::vector<int64_t> more;
    std::ranges::set_difference(larger, sample, std::back_inserter(more));
    readBlocks(more);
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
    SimilarPattern pattern;
    SimilarTerms found;
  };

  Query::Context& context;
  const TypedWords& typed;
  SpellingChoice* choice;
  MemPool& pool;
  MemPool readers;  // of the dictionaries
  MemPool scratch;  // for one word
  uint8_t allowed;  // up to the loosest reading
  int64_t splittable;  // a word in more documents is not
  std::vector<Group> groups;
  MultiTermBudget& budget;
  Examined examined;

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

  Spelling lookUp(size_t group, std::string_view term, bool typed) {
    auto docFreq = scratch.make_span_zeroed<int64_t>(this->typed.fields.size());
    for (Dictionary& d : groups[group].dictionaries) {
      if ((d.words || typed) && d.terms->seek(term)) docFreq[d.field] += d.terms->docFreq();
    }
    return spell(group, term, docFreq);
  }

  // Splits compare by the documents of the field that has them in most, and the
  // leftmost of equals is the greatest.
  using Rank = std::pair<int64_t, int64_t>;

  // A division of a word into two, and what is known of its documents by field.
  struct Split {
    int64_t order;  // falls from left to right
    Spelling spelling;
    std::vector<std::pair<size_t, SplitCount>> counts;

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
  void addSplit(size_t group, std::string_view word, int64_t present, uint8_t readings,
                std::vector<Spelling>& spellings) {
    static constexpr int64_t FEW = 16;  // too few to estimate a frequency from
    // What a split has to reach. Rises to what is certain of the best one.
    Rank enough{std::max<int64_t>(present, 1), std::numeric_limits<int64_t>::min()};
    const int64_t first = std::max<int64_t>(typed.rules.splitSample / SplitCount::BLOCK / 16, 1);
    const int64_t last = 16 * first;
    std::vector<Split> splits;
    std::string_view kept = copy(word);
    for (auto [before, behind] : halvesOf(kept)) {
      Spelling left = lookUp(group, before, false);
      if (left.count < enough.first) continue;
      Spelling right = lookUp(group, behind, false);
      Split split{.order = -(int64_t)splits.size(),
                  .spelling = {.term = before, .second = behind, .group = (int32_t)group,
                               .kind = Spelling::Kind::SPLIT, .readings = readings}, .counts = {}};
      for (size_t f = 0; f < left.docFreq.size(); f++) {
        int64_t docs = std::min(left.docFreq[f], right.docFreq[f]);
        if (docs > 0) split.counts.push_back({f, SplitCount(scratch, docs, last, present > 0)});
      }
      splits.push_back(std::move(split));
    }

    for (int64_t parts = first; parts <= last; parts *= 4) {
      std::erase_if(splits, [&](const Split& split) { return split.most() < enough; });
      if (splits.empty()) return;
      bool certain = splits.size() == 1 && splits[0].least() >= enough;
      // What is read of the greatest ones may be enough to leave out the others.
      std::ranges::sort(splits, std::ranges::greater(), &Split::most);
      for (Split& split : splits) {
        if (split.most() < enough) continue;
        for (auto& [f, count] : split.counts) {
          if (certain && count.least() >= FEW && !count.countsAll()) continue;
          count.readSample(context, split.spelling, typed.fields[f].name, parts);
        }
        enough = std::max(enough, split.least());
      }
    }
    Split& best = *std::ranges::max_element(splits, {}, &Split::estimate);
    if (best.estimate() < enough) return;

    auto docFreq = scratch.make_span_zeroed<int64_t>(typed.fields.size());
    auto unseen = pool.make_span_zeroed<bool>(typed.fields.size());
    for (const auto& [f, count] : best.counts) {
      docFreq[f] = count.estimate();
      unseen[f] = count.least() == 0 && count.most() > 0;
    }
    best.spelling.docFreq = docFreq;
    best.spelling.unseen = unseen;
    best.spelling.count = most(docFreq);
    add(spellings, best.spelling);
  }

  Spelling spell(size_t group, const SimilarTerm& found) {
    auto docFreq = scratch.make_span<int64_t>(found.stats.size());
    std::ranges::transform(found.stats, docFreq.begin(), &Similarity::TermStats::docFreq);
    return spell(group, found.term, docFreq);
  }

  // Finds all terms within reach, or returns false.
  bool run(Search& search, size_t group) {
    if (search.reach == 0) return true;
    for (Dictionary& d : groups[group].dictionaries) {
      if (!d.words) continue;
      auto table = context.termHeads().find(context.topReader, d.segment, d.record, *d.terms, search.pattern);
      if (!visitSimilar(scratch, *d.terms, table.get(), search.pattern, &examined, [&](const SimilarRange& range) {
            search.found.add(*d.terms, range, d.field);
          })) {
        return false;
      }
    }
    return true;
  }

  void addMarks(const Search& search, size_t group, const std::vector<std::string>& forms, uint8_t readings,
                std::vector<Spelling>& spellings) {
    for (const std::string& form : forms) {
      // Most forms are one edit away, so a search has already met them.
      const SimilarTerm* near = search.found.find(form);
      if (near == nullptr && search.reach > 0 && search.pattern.edits(form)) continue;
      Spelling s = near != nullptr ? spell(group, *near) : lookUp(group, form, false);
      if (s.count == 0) continue;
      s.kind = Spelling::Kind::MARK;
      s.readings = readings;
      add(spellings, s);
    }
  }

  // The best ones. What is typed, or differs only by a mark, is not one as well.
  void addCorrections(Search& search, size_t group,
                      std::span<const Spelling> marked,  // Aliases spellings. Read it before appending.
                      uint8_t readings, int64_t commonCount, std::span<int64_t> correctionDocFreq, Edge& edge,
                      std::vector<Spelling>& spellings) {
    search.found.removeIf([&](const SimilarTerm& term) {
      return term.edits == 0 || (term.edits > search.always && term.count() < commonCount)
          || std::ranges::binary_search(marked, term.term, {}, &Spelling::term);
    });
    edge.candidates += (int64_t)search.found.all().size();
    for (const SimilarTerm& term : search.found.best(Spellings::MAX_CORRECTIONS)) {
      Spelling s = spell(group, term);
      s.kind = Spelling::Kind::CORRECTION;
      s.readings = readings;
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
        allowed((uint8_t)((bit(typed.rules.loosest) << 1) - 1)),
        splittable(std::max(typed.rules.splitCount, (int64_t)context.topReader.maxDoc() / typed.rules.splitShare)),
        groups(groupsOf(typed)),
        budget(choice ? choice->budget : context.multiTermBudget()),
        examined(budget.scanAllowance()) {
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
        group.dictionaries.push_back({f, segment, *record, readers.make<TermsEnum>(readers, segment.postingsReader(), *record), words});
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
    uint8_t spaced = free ? ALL : SPACED;
    uint8_t corrected = free ? ALL & ~bit(Reading::SPACING) : bit(Reading::CORRECTED);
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
      if (word->kind == Kind::TYPED && whole(*word) && (corrected & allowed)) {
        int letters = fuzzy_units::count(word->form);
        always = editsFrom(letters, typed.rules.lengths.value_or(std::pair(5, 9)));
        int ifCommon = typed.rules.lengths ? always : editsFrom(letters, {4, 7});
        // Do not look for what cannot be frequent enough.
        reach = commonCount > groups[(size_t)word->group].mostDocuments ? always : ifCommon;
      }
      searches.push_back({word->form, always, reach, SimilarPattern(word->form, reach),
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
      if (!choice) context.warn("typo_tolerance_limited", message);
      else if (!context.planningContext().quiet) choice->warnings.warnOnce("typo_tolerance_limited", message);
    }

    std::span<int64_t> correctionDocFreq;
    if (!correctionsKnown) correctionDocFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
    std::vector<Spelling> spellings;
    for (size_t i = 0; i < words.size(); i++) {
      const Word& word = *words[i];
      size_t group = (size_t)word.group;
      auto known = earlier ? spellingsOfWord(kept) : std::span<const Spelling>();
      Spelling written = earlier ? known.front() : lookUp(group, word.form, word.kind == Kind::VALUE);
      edge.count = std::max(edge.count, written.count);
      if (earlier) {
        spellings.insert(spellings.end(), known.begin(), known.end());
      } else {
        written.readings = closesSpace(word) ? SPACED : ALL;
        add(spellings, written);
      }
      if (correctionsKnown || word.kind == Kind::VALUE) continue;
      if (word.kind == Kind::JOIN) {
        if (!earlier && word.mark > 0 && (written.readings & allowed)) {
          addMarks(searches[i], group, markedJoins(word), written.readings, spellings);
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
      } else if (spaced & allowed) {
        if (whole(word) && present <= splittable) addSplit(group, word.form, present, spaced, spellings);
        marks = spellings.size();
        addMarks(searches[i], group, markedForms(word.form), spaced, spellings);
      }
      if (!earlier || searches[i].reach > 0) {
        addCorrections(searches[i], group, std::span(spellings).subspan(marks), corrected, commonCount,
                       correctionDocFreq, edge, spellings);
      }
    }

    // Every retained spelling allows CORRECTED. Recover that bit when the
    // previous choice was projected to SPACING, then project to this step.
    uint8_t wider = earlier ? bit(Reading::CORRECTED) : 0;
    if (correctionsKnown) {
      edge.candidates = earlier->candidates;
      edge.correctionDocFreq = earlier->correctionDocFreq;
      for (Spelling& s : spellings) s.readings = (s.readings | wider) & allowed;
    } else {
      // Beside a replacement that is no edit every correction of a word that is
      // nowhere is a further one. Those of other words compare among themselves.
      int nearest = SimilarPattern::MAX_EDITS;
      for (const Spelling& s : spellings) {
        if (s.kind == Spelling::Kind::CORRECTION || (free && s.kind != Spelling::Kind::TYPED)) {
          nearest = std::min(nearest, s.edits);
        }
      }
      for (Spelling& s : spellings) {
        for (int e = nearest; e < s.edits; e++) s.discount *= FURTHER_EDIT;
        s.readings = (s.readings | wider) & allowed;
      }
      edge.correctionDocFreq = correctionDocFreq;
    }
    edge.spellings = pool.copy_span(std::span(spellings));
    return edge;
  }

  const Spellings& all(const Spellings* earlier) {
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
    return *pool.make<Spellings>(Spellings{.edges = pool.copy_span(std::span(edges))});
  }
};

} // namespace

bool TypedWords::isMark(std::string_view between, std::string_view before, std::string_view after) {
  auto digit = [](char c) { return c >= '0' && c <= '9'; };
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
  return before == words;
}

const Spellings& Spellings::choose(Query::Context& context, const TypedWords& typed, SpellingChoice* choice) {
  const Spellings* earlier = nullptr;
  if (choice && choice->isFor(typed)) {
    assert(choice->reader == &context.topReader);
    Reading loosest = choice->typed->rules.loosest;
    if (loosest == typed.rules.loosest) return *choice->spellings;
    if (loosest == Reading::SPACING && typed.rules.loosest == Reading::CORRECTED) earlier = choice->spellings;
  }
  const auto& result = Chooser(context, typed, choice).all(earlier);
  if (choice) {
    choice->typed = &typed;
    choice->spellings = &result;
    choice->reader = &context.topReader;
  }
  return result;
}

} // namespace luxir
