// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Spellings.h"

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <ranges>
#include <string>
#include <tuple>
#include <vector>

#include <uni_algo/prop.h>

#include "PhraseQuery.h"
#include "SimilarTerms.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/util/random.h"

namespace luxir {
namespace {

constexpr uint8_t bit(Reading reading) { return (uint8_t)(1 << (int)reading); }
constexpr uint8_t ALL = bit(Reading::TYPED) | bit(Reading::SPACING) | bit(Reading::CORRECTED);
constexpr uint8_t SPACED = bit(Reading::SPACING) | bit(Reading::CORRECTED);

constexpr float FURTHER_EDIT = 0.25f;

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

// Counts the documents of a field that have a split, as far as that is wanted.
// The posting blocks of the rarer half, segment after segment, are divided into
// strata of equal size, and one block is read of each, anywhere in it. To read
// more the strata are divided. What was read stays part of the sample, until all
// blocks are. It depends on nothing but the reader and the two words.
class SplitCount {
  static constexpr int64_t BLOCK = Postings::DOCS_BLOCK_SIZE;

  // The rarer half in a segment that has both.
  struct Half {
    IndexReader::Segment* segment;
    const TermsEnum::PostingsState* state;
    int64_t firstBlock;
  };

  struct Stratum {
    int64_t begin;
    int64_t end;
    int64_t place;
    bool isRead = false;

    static Stratum make(int64_t begin, int64_t end) {
      return {begin, end, begin + SplitMix64((uint64_t)begin * 31 + (uint64_t)end).rint(end - begin)};
    }
  };

  MemPool* pool;
  Query::Weight* phrase = nullptr;
  std::vector<Half> halves;
  std::vector<Stratum> strata;
  int64_t blocks = 0;
  int64_t docs;  // that have the rarer half
  int64_t read = 0;
  int64_t found = 0;

  void divide(int64_t sample) {
    std::vector<Stratum> divided;
    auto into = [&](int64_t begin, int64_t end, int64_t parts, const Stratum* whole) {
      for (int64_t i = 0; i < parts; i++) {
        int64_t from = begin + (end - begin) * i / parts;
        int64_t to = begin + (end - begin) * (i + 1) / parts;
        if (from == to) continue;
        bool isRead = whole != nullptr && from <= whole->place && whole->place < to;
        divided.push_back(isRead ? Stratum{from, to, whole->place, true} : Stratum::make(from, to));
      }
    };
    if (strata.empty()) into(0, blocks, std::clamp<int64_t>(sample / BLOCK, 1, blocks), nullptr);
    for (const Stratum& stratum : strata) into(stratum.begin, stratum.end, 4, &stratum);
    strata.swap(divided);
  }

  void readStrata() {
    size_t h = halves.size();
    PhraseQuery::Scorer* scorer = nullptr;
    DocsOnlyEnum* postings = nullptr;
    int32_t group = -1;
    std::array<int32_t, DocsEnumMeta::L1_PERIOD + 1> starts;  // of the blocks of the group
    for (Stratum& stratum : strata) {
      if (stratum.isRead) continue;
      stratum.isRead = true;
      size_t at = h == halves.size() ? 0 : h;
      while (at + 1 < halves.size() && halves[at + 1].firstBlock <= stratum.place) at++;
      const Half& half = halves[at];
      if (at != h) {
        h = at;
        scorer = (PhraseQuery::Scorer*)phrase->createScorer(*pool, *half.segment);
        postings = nullptr;
        group = -1;
      }
      int32_t block = (int32_t)(stratum.place - half.firstBlock);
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

public:
  // No more than docs documents have the split. The two words live as long as the
  // request.
  SplitCount(MemPool& pool, int64_t docs) : pool(&pool), docs(docs) {}

  bool complete() const { return read == docs; }
  int64_t least() const { return found; }
  int64_t most() const { return found + docs - read; }
  int64_t estimate() const {
    return read == 0 ? docs : std::clamp((int64_t)((double)found * (double)docs / (double)read), least(), most());
  }

  double matching() const { return read == 0 ? 0 : (double)found / (double)read; }

  void readMore(Query::Context& context, const Spelling& split, std::string_view field, int64_t sample) {
    if (phrase == nullptr) {
      phrase = &split.phrase(context, field);
      CachedFieldInfo& info = *context.getCachedFieldInfo(field);
      auto* first = context.getCachedTerminfo(info, split.term, TERM_STATS | TERM_DOCS);
      auto* second = context.getCachedTerminfo(info, split.second, TERM_STATS | TERM_DOCS);
      docs = 0;
      for (auto& segment : context.topReader.segments()) {
        auto* rarer = first->docFreq(segment.ord) <= second->docFreq(segment.ord) ? first : second;
        if (rarer->docFreq(segment.ord) == 0 || phrase->countShortcut(segment, nullptr).maxMatches == 0) continue;
        halves.push_back({&segment, rarer->docsState((size_t)segment.ord), blocks});
        docs += rarer->docFreq(segment.ord);
        blocks += (rarer->docFreq(segment.ord) + BLOCK - 1) / BLOCK;
      }
      if (blocks == 0) return;
    }
    divide(sample);
    readStrata();
  }
};

class Chooser {
  using Edge = Spellings::Edge;
  using Word = TypedWords::Word;
  using Kind = Word::Kind;

  // One field's terms in one segment.
  struct Dictionary {
    size_t field;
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
  MemPool& pool;
  MemPool readers;  // of the dictionaries
  MemPool scratch;  // for one word
  uint8_t allowed;  // up to the loosest reading
  int64_t splittable;  // a word in more documents is not
  std::vector<Group> groups;
  Examined examined;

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

  // A division of a word into two, and what is known of its documents by field.
  struct Split {
    size_t at;  // from left to right
    Spelling spelling;
    std::vector<std::pair<size_t, SplitCount>> counts;

    // The largest of any field.
    int64_t largest(int64_t (SplitCount::*count)() const) const {
      int64_t largest = 0;
      for (const auto& [field, of] : counts) largest = std::max(largest, (of.*count)());
      return largest;
    }
    int64_t least() const { return largest(&SplitCount::least); }
    int64_t most() const { return largest(&SplitCount::most); }
    int64_t estimate() const { return largest(&SplitCount::estimate); }
    // The share of the documents read that have it.
    double matching() const {
      double matching = 0;
      for (const auto& [field, count] : counts) matching = std::max(matching, count.matching());
      return matching;
    }
  };

  void readMore(Split& split) {
    std::pair<size_t, SplitCount>* next = nullptr;
    for (auto& count : split.counts) {
      if (!count.second.complete() && (next == nullptr || count.second.most() > next->second.most())) next = &count;
    }
    next->second.readMore(context, split.spelling, typed.fields[next->first].name, typed.rules.splitSample);
  }

  // The division that most documents have as two words next to each other, the
  // leftmost of equals. Fewer than have the word itself are not enough. Which one
  // it is does not depend on an estimate, only how much is read to be certain.
  void addSplit(size_t group, std::string_view word, int64_t present, uint8_t readings,
                std::vector<Spelling>& spellings) {
    if (readings == 0) return;
    static constexpr int64_t FEW = 16;  // too few to estimate from
    int64_t enough = std::max<int64_t>(present, 1);
    std::vector<Split> splits;
    std::string_view kept = copy(word);
    auto halves = halvesOf(kept);
    for (size_t i = 0; i < halves.size(); i++) {
      auto [first, second] = halves[i];
      Spelling left = lookUp(group, first, false);
      if (left.count < enough) continue;
      Spelling right = lookUp(group, second, false);
      Split split{.at = i, .spelling = {.term = first, .second = second, .group = (int32_t)group,
                                        .kind = Spelling::Kind::SPLIT, .readings = readings}, .counts = {}};
      for (size_t f = 0; f < left.docFreq.size(); f++) {
        int64_t docs = std::min(left.docFreq[f], right.docFreq[f]);
        if (docs > 0) split.counts.push_back({f, SplitCount(scratch, docs)});
      }
      splits.push_back(std::move(split));
    }

    auto beats = [](const Split& a, int64_t count, const Split& b, int64_t other) {
      return count > other || (count == other && a.at < b.at);
    };
    // The one with most, by what is certain, possible or likely.
    auto leader = [&](int64_t (Split::*count)() const, const Split* but) {
      Split* leader = nullptr;
      for (Split& split : splits) {
        if (&split == but) continue;
        if (leader == nullptr || beats(split, (split.*count)(), *leader, (leader->*count)())) leader = &split;
      }
      return leader;
    };
    for (;;) {
      std::erase_if(splits, [&](const Split& split) { return split.most() < enough; });
      if (splits.empty()) return;
      Split* likely = leader(&Split::least, nullptr);
      Split* rival = leader(&Split::most, likely);
      if (likely->least() >= enough && (rival == nullptr || beats(*likely, likely->least(), *rival, rival->most()))) {
        std::swap(splits[0], *likely);
        break;
      }
      // Each document that is read brings the likely one closer to all others by
      // its share of matches, or takes one from what the greatest rival can have.
      likely = leader(&Split::estimate, nullptr);
      rival = leader(&Split::most, likely);
      auto open = [](const Split& split) { return split.least() < split.most(); };
      bool readRival = !open(*likely);
      if (open(*likely) && likely->least() >= enough && open(*rival)) {
        auto rivals = std::ranges::count_if(splits, [&](const Split& split) {
          return &split != likely && !beats(*likely, likely->least(), split, split.most());
        });
        readRival = !beats(*likely, likely->estimate(), *rival, rival->most())
            || likely->matching() * (double)rivals < 1 - rival->matching();
      }
      readMore(readRival ? *rival : *likely);
    }

    auto docFreq = scratch.make_span_zeroed<int64_t>(typed.fields.size());
    for (auto& [f, count] : splits[0].counts) {
      while (!count.complete() && count.least() < FEW) {
        count.readMore(context, splits[0].spelling, typed.fields[f].name, typed.rules.splitSample);
      }
      docFreq[f] = count.estimate();
    }
    splits[0].spelling.docFreq = docFreq;
    splits[0].spelling.count = most(docFreq);
    add(spellings, splits[0].spelling);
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
      // Segments hold no TermHeads table, so this walks the dictionary.
      if (!visitSimilar(scratch, *d.terms, nullptr, search.pattern, &examined, [&](const SimilarRange& range) {
            search.found.add(*d.terms, range, d.field);
          })) {
        return false;
      }
    }
    return true;
  }

  void addMarks(const Search& search, size_t group, const std::vector<std::string>& forms, uint8_t readings,
                std::vector<Spelling>& spellings) {
    if (readings == 0) return;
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
  void addCorrections(Search& search, size_t group, const std::vector<std::string>& marked, uint8_t readings,
                      int64_t commonCount, std::span<int64_t> correctionDocFreq, Edge& edge,
                      std::vector<Spelling>& spellings) {
    search.found.removeIf([&](const SimilarTerm& term) {
      return term.edits == 0 || (term.edits > search.always && term.count() < commonCount)
          || std::ranges::binary_search(marked, term.term);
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
  Chooser(Query::Context& context, const TypedWords& typed)
      : context(context), typed(typed), pool(context.pool),
        allowed((uint8_t)((bit(typed.rules.loosest) << 1) - 1)),
        splittable(std::max(typed.rules.splitCount, (int64_t)context.topReader.maxDoc() / typed.rules.splitShare)),
        groups(groupsOf(typed)),
        examined(context.multiTermBudget().scanAllowance()) {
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
        group.dictionaries.push_back({f, readers.make<TermsEnum>(readers, segment.postingsReader(), *record), words});
      }
    }
  }

  // What the words over the same places have. present is how many documents have
  // one of the typed places, by whatever word.
  Edge edge(std::span<const Word* const> words, int64_t present) {
    auto guard = scratch.rewindScopeGuard();
    Edge edge{.first = words[0]->first, .places = words[0]->places};
    bool marked = typed.places[(size_t)edge.first].next == TypedWords::Link::MARK;
    // A word that is nowhere is replaced for free.
    bool free = present == 0 && typed.rules.replaceMissing;
    uint8_t spaced = (free ? ALL : SPACED) & allowed;
    uint8_t corrected = (free ? ALL & ~bit(Reading::SPACING) : bit(Reading::CORRECTED)) & allowed;
    int64_t commonCount = typed.rules.common * present;

    std::vector<Search> searches;
    bool complete = true;
    for (const Word* word : words) {
      int always = 0;
      int reach = 0;
      if (word->kind == Kind::TYPED && word->places == 1 && corrected != 0) {
        int letters = fuzzy_units::count(word->form);
        always = editsFrom(letters, typed.rules.lengths.value_or(std::pair(5, 9)));
        int ifCommon = typed.rules.lengths ? always : editsFrom(letters, {4, 7});
        // Do not look for what cannot be frequent enough.
        reach = commonCount > groups[(size_t)word->group].mostDocuments ? always : ifCommon;
      }
      searches.push_back({word->form, always, reach, SimilarPattern(word->form, reach),
                          SimilarTerms(scratch, typed.fields.size())});
      complete = complete && run(searches.back(), (size_t)word->group);
    }
    if (!complete) {
      for (Search& search : searches) {
        search.found.clear();
        search.reach = 0;
      }
      context.warn("typo_tolerance_limited", std::format(
          "'{}' is not corrected: finding its corrections takes more dictionary terms than the {} "
          "that one request may examine", words[0]->form, context.multiTermBudget().getLimits().maxTermsExamined));
    }

    auto correctionDocFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
    std::vector<Spelling> spellings;
    for (size_t i = 0; i < words.size(); i++) {
      const Word& word = *words[i];
      size_t group = (size_t)word.group;
      Spelling written = lookUp(group, word.form, word.kind == Kind::VALUE);
      written.readings = (word.kind == Kind::JOIN && !marked ? SPACED : ALL) & allowed;
      edge.count = std::max(edge.count, written.count);
      add(spellings, written);
      if (word.kind == Kind::VALUE) continue;
      if (word.kind == Kind::JOIN) {
        if (word.mark > 0) addMarks(searches[i], group, markedJoins(word), written.readings, spellings);
        continue;
      }
      for (size_t f = 0; f < typed.fields.size(); f++) {
        correctionDocFreq[f] = std::max(correctionDocFreq[f], written.docFreq[f]);
      }
      if (word.places == 1 && present <= splittable) addSplit(group, word.form, present, spaced, spellings);
      std::vector<std::string> marks = markedForms(word.form);
      addMarks(searches[i], group, marks, spaced, spellings);
      addCorrections(searches[i], group, marks, corrected, commonCount, correctionDocFreq, edge, spellings);
    }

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
    }
    edge.spellings = pool.copy_span(std::span(spellings));
    edge.correctionDocFreq = correctionDocFreq;
    return edge;
  }

  const Spellings& all() {
    std::vector<const Word*> words;
    for (const Word& word : typed.words) {
      if (word.kind == Kind::JOIN && typed.places[(size_t)word.first].next != TypedWords::Link::MARK
          && typed.rules.loosest == Reading::TYPED) {
        continue;
      }
      words.push_back(&word);
    }
    auto placesOf = [](const Word* word) { return std::pair(word->end(), word->places); };
    std::ranges::stable_sort(words, {}, [&](const Word* word) { return std::pair(placesOf(word), word->group); });

    // How many documents have what was typed at a place, in one word or in one
    // that covers its neighbors too.
    std::vector<int64_t> present(typed.places.size());
    for (const Word* word : words) {
      if (word->kind == Kind::JOIN) continue;
      auto guard = scratch.rewindScopeGuard();
      int64_t count = lookUp((size_t)word->group, word->form, word->kind == Kind::VALUE).count;
      for (int32_t p = word->first; p < word->end(); p++) present[(size_t)p] = std::max(present[(size_t)p], count);
    }

    // What is typed twice is looked for once: what may be examined could be used up
    // the second time, and a word then corrected in one place only.
    std::map<std::tuple<std::vector<Word>, TypedWords::Link, int64_t>, size_t> chosen;
    std::vector<Edge> edges;
    for (auto same : words | std::views::chunk_by([&](auto* a, auto* b) { return placesOf(a) == placesOf(b); })) {
      const Word& one = *same.front();
      int64_t count = std::ranges::max(std::span(present).subspan((size_t)one.first, (size_t)one.places));
      std::vector<Word> anywhere;
      for (const Word* word : same) {
        anywhere.push_back(*word);
        anywhere.back().first = 0;
      }
      auto [before, fresh] = chosen.try_emplace(
          {std::move(anywhere), typed.places[(size_t)one.first].next, count}, edges.size());
      edges.push_back(fresh ? edge(std::span(same), count) : edges[before->second]);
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

const Spellings& Spellings::choose(Query::Context& context, const TypedWords& typed) {
  return Chooser(context, typed).all();
}

} // namespace luxir
