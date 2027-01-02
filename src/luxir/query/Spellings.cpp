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
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include <boost/container/small_vector.hpp>
#include <uni_algo/prop.h>

#include "DigitEdits.h"
#include "PhraseQuery.h"
#include "PrefixFrequency.h"
#include "PrefixPair.h"
#include "QueryPrep.h"
#include "QueryStats.h"
#include "SimilarTerms.h"
#include "TermInSetQuery.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/RequestControl.h"

namespace luxir {
namespace {

constexpr float FURTHER_EDIT = 0.25f;

// The written spelling comes first, even when it is nowhere. Each form in
// TypedWords has one such run of spellings in its edge.
std::span<const Spelling> spellingsOfWord(std::span<const Spelling>& edge) {
  auto next = std::ranges::find_if(edge.subspan(1), [](const Spelling& s) {
    return s.kind == Spelling::Kind::TYPED || (s.kind == Spelling::Kind::COMPLETION && s.edits == 0);
  });
  auto word = edge.first((size_t)(next - edge.begin()));
  edge = edge.subspan(word.size());
  return word;
}

// Hyphens, apostrophes and the point, which a word may gain or lose. In byte order.
constexpr std::array<std::string_view, 6> MARKS = {"'", "-", ".", "\u2010", "\u2011", "\u2019"};

bool digit(char c) { return c >= '0' && c <= '9'; }

bool joinsThousands(std::string_view before, std::string_view behind) {
  return digit(before.back()) && digit(behind.front()) && TypedWords::isMark(",", before, behind);
}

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

// With a point behind each letter but the last, y.m.c.a for ymca. Empty for fewer than
// three letters, or if it has anything else.
std::string pointedForm(std::string_view word) {
  auto letters = TypedWords::casedLetters(word);
  std::string form;
  if (letters.size() < 3) return form;
  for (std::string_view letter : letters) form.append(form.empty() ? "" : ".").append(letter);
  return form;
}

// The word with one mark more, anywhere inside it, and without its own, and the pointed form
// if there is one. Sorted.
std::vector<std::string> markedForms(std::string_view word, std::string pointed) {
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
  if (!pointed.empty()) forms.push_back(std::move(pointed));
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

// Two words written together, with a mark between them, or single letters with points.
std::vector<std::string> markedJoins(const TypedWords::Word& join) {
  std::vector<std::string> forms;
  if (join.mark == 0) {
    if (join.joinsLetters()) forms.push_back(pointedForm(join.form));
    return forms;
  }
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

// Counts the documents of a field that have two words side by side, which are the halves
// of a split or typed so, or a row of letters, in a sample of those that have the rarest
// of them. Their posting blocks, segment after segment, are divided into equal parts, and
// of each part the block a third into it is read. That is one of the sample with four
// times as many parts as well, so samples grow. They depend on nothing but the reader and
// the words.
class PairCount {
  // The rarest word in a segment that has all of them.
  struct Half {
    IndexReader::Segment* segment;
    const TermsEnum::PostingsState* state;
    int64_t firstBlock;
    const DecodedFieldRecord* field = nullptr;
    PairSize size = {};  // of a begun split
    // Of the blocks read, the documents that have it.
    std::unique_ptr<DocSet> having = nullptr;
    int64_t blocksRead = 0;

    int64_t blocks() const { return (state->docFreq + BLOCK - 1) / BLOCK; }
  };

  MemPool* pool;
  PhraseQuery::Weight* phrase = nullptr;
  std::vector<Half> halves;
  struct Block {
    int64_t place;
    int64_t docs;
    int64_t found = 0;
  };
  std::vector<Block> known;  // that were read, in their order
  int64_t blocks = 0;
  int64_t docs;  // that have the rarest word, or as many as can have it beside a completion
  int64_t possible;  // no more documents have the split, whatever the sample says
  int64_t read = 0;
  int64_t found = 0;
  int64_t lastParts;    // of the largest sample
  std::pair<double, double> byChance = {};  // bounds on documents that would have the split
  bool judged;          // found counts, whatever the largest sample has besides
  // Of a begun split: more documents have its first word than the largest sample has, but not more
  // have a completion. Those are not in blocks, so they are read all at once, and no sample decides.
  bool byCompletions = false;

  static double chance(double first, double second, double docs, const Similarity::FieldStats& field,
                       const IndexReader& reader) {
    if (docs == 0 || field.sumTotalTermFreq == 0) return 0;
    const auto tokens = (double)field.sumTotalTermFreq;
    const double pairs = first * second / tokens * ((tokens - (double)field.docsWithField) / tokens);
    return -docs * std::expm1(-pairs / docs) * ((double)reader.liveDocs() / (double)reader.maxDoc());
  }

  static double prefixChance(Query::Context& context, CachedFieldInfo& info, const Spelling& split,
                             int64_t rightDocs) {
    auto* left = context.getCachedTerminfo(info, split.term, TERM_STATS);
    if (!left) return 0;
    return chance((double)left->termStats.totalTermFreq, (double)rightDocs,
                  (double)std::min(left->termStats.docFreq, rightDocs), info.fieldStats, context.topReader);
  }

  void boundPrefixChance(Query::Context& context, const Spelling& split, std::string_view field,
                         const PrefixFrequency& prefix) {
    auto& info = *context.getCachedFieldInfo(field);
    const auto& stats = prefix.statistics();
    auto low = prefixChance(context, info, split, stats.lower);
    auto high = stats.upper == stats.lower ? low : prefixChance(context, info, split, stats.upper);
    byChance = {low, high};
  }

  double expectedIn(double expected, int64_t documents) const { return expected * ((double)documents / (double)docs); }

  static bool tooFew(int64_t seen, double expected) {
    return std::sqrt((double)seen + 1) + 3 < std::sqrt(expected);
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

  std::unique_ptr<DocSet> readRanges(const Half& half, const Spelling& split, std::span<const PrefixPair::Range> ranges,
                                   RequestMemTracker& tracker) {
    if (phrase) {
      DocSetBuilder docs(half.segment->maxDoc());
      auto* scorer = phrase->createWordScorer(*pool, *half.segment);
      if (!scorer) return docs.build();
      for (auto [from, to] : ranges) {
        for (int32_t doc = from; (doc = scorer->advanceWindow(doc, to)) < to; doc++) docs.add(doc);
      }
      return docs.build();
    }
    auto size = half.size;
    size.leftDocs = (int32_t)std::min<int64_t>(size.leftDocs, (int64_t)ranges.size() * BLOCK);
    size.leftPositions = (int64_t)((double)size.leftPositions * size.leftDocs / half.size.leftDocs);
    return PrefixPair::read(*half.segment, *half.field, split.term, split.second, ranges, size, tracker);
  }

  void readCompletions(const Spelling& split, RequestMemTracker& tracker) {
    found = 0;
    for (Half& half : halves) {
      const PrefixPair::Range whole{0, half.segment->maxDoc()};
      half.having = PrefixPair::read(*half.segment, *half.field, split.term, split.second, {&whole, 1}, half.size, tracker);
      half.blocksRead = half.blocks();
      auto* live = half.segment->liveDocSet();
      found += live ? DocSet::intersectionCard(half.having.get(), live) : half.having->card();
    }
    read = docs;
  }

  // Forward only.
  void readBlocks(std::span<const int64_t> places, const Spelling& split, RequestMemTracker& tracker) {
    size_t h = 0;
    const size_t before = known.size();
    BlockRanges boundaries;
    std::vector<PrefixPair::Range> ranges;
    auto readHalf = [&] {
      if (ranges.empty()) return;
      Half& half = halves[h];
      auto docs = readRanges(half, split, ranges, tracker);
      // The count chooses the spelling. The set supplies raw membership once all blocks were read.
      auto* live = half.segment->liveDocSet();
      auto range = ranges.begin();
      auto* block = &known.back() - (ranges.size() - 1);
      docs->forEach([&](int32_t doc) LUXIR_INLINE {
        for (; doc >= range->to; ++range) block++;
        block->found += !live || live->get(doc);
      });
      half.blocksRead += (int64_t)ranges.size();
      ranges.clear();
      if (half.having) {
        std::array both{half.having.get(), docs.get()};
        half.having = DocSet::union_(both);
      } else {
        half.having = std::move(docs);
      }
    };
    for (int64_t place : places) {
      size_t at = h;
      while (at + 1 < halves.size() && halves[at + 1].firstBlock <= place) at++;
      const Half& half = halves[at];
      if (at != h) readHalf();
      h = at;
      int32_t block = (int32_t)(place - half.firstBlock);
      ranges.push_back(boundaries.at(*pool, half, block));
      known.push_back({place, std::min<int64_t>(half.state->docFreq - block * BLOCK, BLOCK)});
      if (SkipStats::enabled) SkipStats::typoPairSampleDocs += known.back().docs;
    }
    readHalf();
    std::ranges::inplace_merge(known, known.begin() + (ptrdiff_t)before, {}, &Block::place);
  }

  // The blocks of a sample with so many parts.
  std::vector<int64_t> placesOf(int64_t parts) const {
    if (fits(parts)) parts = blocks;
    std::vector<int64_t> places((size_t)parts);
    for (int64_t i = 0; i < parts; i++) places[(size_t)i] = (3 * i + 1) * blocks / (3 * parts);
    return places;
  }

  // The lists of a great many words take longer to open than a sample to read: then they are
  // opened once, for the largest one.
  bool readsAhead() const {
    int64_t lists = 0;
    for (const Half& half : halves) lists += half.size.ends.terms;
    return 3 * lists > std::min(docs, lastParts * BLOCK);
  }

  bool fits(int64_t parts) const { return docs <= parts * BLOCK; }

public:
  static constexpr int64_t BLOCK = Postings::DOCS_BLOCK_SIZE;

  // No more than docs documents have the split. The two words live as long as the
  // request. If it is to be proven, the split counts only if the largest sample does
  // not have fewer than by chance.
  PairCount(MemPool& pool, int64_t docs, int64_t lastParts, bool proven)
      : pool(&pool), docs(docs), possible(docs), lastParts(lastParts), judged(!proven) {}

  // The split as it was counted. The documents go with it where all were read. Of one with an
  // unfinished half the prefix is given.
  CountedSplit counted(Query::Context& context, const PrefixFrequency* prefix) {
    size_t n = context.numSegments();
    auto upper = context.pool.make_span_zeroed<int32_t>(n);
    std::span segments(arenaCreate<std::unique_ptr<CountedSplit::Segment[]>>(
        context.arena(), std::make_unique<CountedSplit::Segment[]>(n))->get(), n);
    for (Half& half : halves) {
      auto ord = (size_t)half.segment->ord;
      auto& pair = segments[ord];
      upper[ord] = prefix ? std::min(half.state->docFreq, prefix->segments()[ord].upper()) : half.state->docFreq;
      pair.size = half.size;
      if (half.blocksRead == half.blocks() && PrefixPair::docsForTests == PrefixPair::Docs::AUTO) {
        auto* docs = pair.docs.keep(context.planningContext().memoryTracker, std::move(half.having));
        if (docs) upper[ord] = docs->card();
      }
    }
    return {upper, segments};
  }

  int64_t docsRead() const { return read; }
  int64_t least() const { return judged ? found : 0; }
  int64_t most() const { return std::min(possible, found + docs - read); }
  // 0 if no document was seen to have it.
  int64_t estimate() const {
    return found == 0 ? 0 : std::clamp((int64_t)((double)found * (double)docs / (double)read), least(), most());
  }

  bool fewerThanChance() const { return !judged && tooFew(found, expectedIn(byChance.first, read)); }

  // Reads no more: takes the sample for all documents.
  void settle() {
    if (fewerThanChance()) return refuse();
    found = estimate();
    read = docs;
    judged = true;
  }

  void refuse() { docs = read = found = 0; }

  // By chance, of two whole words.
  double expected() const { return byChance.first; }
  // Whether it can be in so many documents, for all that is known and by what the sample has.
  bool canReach(double documents) const {
    return (double)most() >= documents && !tooFew(found, expectedIn(documents, read));
  }

  struct Evidence {
    int64_t count = 0;
    bool byAccident = true;  // clearly fewer have the two than chance predicts
    bool tenfold = false;

    bool operator==(const Evidence&) const = default;
  };

  static Evidence evidence(int64_t count, int64_t observed, double expected) {
    return {count, observed == 0 || tooFew(observed, expected), observed > 0 && (double)observed >= 10 * expected};
  }

  Evidence lowerEvidence() const { return evidence(least(), least(), byChance.second); }
  Evidence upperEvidence() const { return evidence(most(), most(), byChance.first); }
  Evidence sampleEvidence() const { return fromSample(byChance.second); }
  Evidence sampleUpperEvidence() const { return fromSample(byChance.first); }
  Evidence fromSample(double expected) const {
    return found == 0 ? Evidence{} : evidence(estimate(), found, expectedIn(expected, read));
  }

  void resolveChance(Query::Context& context, const Spelling& split, const PrefixFrequency& prefix, std::string_view field) {
    auto right = prefix.rawDocuments();
    auto expected = prefixChance(context, *context.getCachedFieldInfo(field), split, right);
    byChance = {expected, expected};
  }

  struct SampleField {
    PairCount* count;
    std::string_view field;
  };

  static void open(Query::Context& context, const Spelling& split, std::span<const SampleField> fields) {
    // The sample measures the whole reader, including leaves the final
    // query's membership proof excludes.
    auto& reader = context.wholeReader();
    TermReadUse::Uses streams;
    const auto row = split.row();
    for (const auto& [count, name] : fields) {
      if (count->blocks != 0) continue;
      auto* field = reader.getCachedFieldInfo(name);
      count->docs = 0;
      boost::container::small_vector<CachedTermInfo*, 3> words;
      for (size_t i = 0; i < row.size(); ++i) {
        auto* info = reader.getCachedTerminfo(*field, row.term(i), TERM_STATS);
        if (!info) break;  // an overlay of every segment rules it out
        words.push_back(info);
      }
      if (words.size() != row.size()) continue;
      auto& query = split.query(reader, name);
      TermReadUse::Uses fieldStreams;
      bool staged = field->staged();
      count->phrase = staged ? query.preparePositionalWeight(reader, fieldStreams)
                             : query.createPositionalWeight(reader, 0);
      if (words.size() == 2) {
        const auto& first = words[0]->termStats;
        const auto& second = words[1]->termStats;
        auto expected = chance((double)first.totalTermFreq, (double)second.totalTermFreq,
            (double)std::min(first.docFreq, second.docFreq), field->fieldStats, reader.topReader);
        count->byChance = {expected, expected};
      }
      if (staged && fieldStreams.empty()) continue;
      for (auto& segment : reader.topReader.segments()) {
        size_t ord = (size_t)segment.ord;
        if (staged ? !fieldStreams.front().segments.test(ord)
                   : count->phrase->countShortcut(segment, nullptr).maxMatches == 0) continue;
        auto* rarest = *std::ranges::min_element(words, {}, [&](auto* word) { return word->docFreq(segment.ord); });
        const auto* state = rarest->statsState(ord);
        if (!state) continue;
        // Binding fills this state in place. Sampling starts after the batch.
        count->halves.push_back({&segment, state, count->blocks});
        count->docs += state->docFreq;
        count->blocks += (state->docFreq + BLOCK - 1) / BLOCK;
      }
      count->possible = count->docs;
      for (const auto& stream : fieldStreams) addStreamUse(streams, stream);
    }
    if (!streams.empty()) reader.bindReadBatch(streams);
  }

  void open(Query::Context& context, const Spelling& split, std::string_view field) {
    const SampleField sample{this, field};
    open(context, split, std::span(&sample, 1));
  }

  // Of a whole word and a beginning.
  void open(Query::Context& context, const Spelling& split, std::string_view field, const PrefixFrequency& prefix) {
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    if (!judged) boundPrefixChance(context, split, field, prefix);
    docs = possible = 0;
    auto frequencies = prefix.segments();
    for (auto& segment : context.topReader.segments()) {
      auto ord = (size_t)segment.ord;
      const auto* record = info.segInfos.at(segment);
      const auto& suffix = frequencies[ord];
      if (!record || !FieldType::hasPositions(record->flags) || suffix.upper() == 0) continue;
      TermsEnum terms(*pool, segment.postingsReader(), *record);
      if (!terms.seek(split.term)) continue;
      auto* left = pool->make<TermsEnum::PostingsState>(terms.docsState());
      halves.push_back({&segment, left, blocks, record, {suffix.terms, left->docFreq, left->totalTermFreq}});
      docs += left->docFreq;
      blocks += (left->docFreq + BLOCK - 1) / BLOCK;
      possible += std::min(left->docFreq, suffix.upper());
    }
    byCompletions = !fits(lastParts) && prefix.statistics().sum <= lastParts * BLOCK;
    if (byCompletions) docs = possible;
  }

  bool readsAll() const { return read == docs; }
  // Whether the largest sample can have all documents.
  bool countsAll() const { return fits(lastParts); }

  // Reads a block of each part, or all blocks if they fit. Completions that are to be
  // read are read once they fit, and nothing before. A later call has the same number
  // of parts, or a power of four times as many.
  void readSample(Query::Context& context, const Spelling& split, std::string_view field, int64_t parts,
                  const PrefixFrequency* prefix) {
    if (blocks == 0) {
      if (prefix) open(context, split, field, *prefix);
      else open(context, split, field);
    }
    sample(context, split, field, parts, prefix);
  }

  void sample(Query::Context& context, const Spelling& split, std::string_view field, int64_t parts,
              const PrefixFrequency* prefix) {
    if (blocks == 0 || readsAll()) return;
    const bool largest = parts == lastParts || fits(parts);
    const bool firstPair = found == 0;
    auto& tracker = context.planningContext().memoryTracker;
    if (byCompletions) {
      if (!fits(parts)) return;
      readCompletions(split, tracker);
    } else {
      const std::vector<int64_t> larger = placesOf(parts);
      if (!std::ranges::includes(known, larger, {}, &Block::place)) {
        std::vector<int64_t> more;
        auto places = known | std::views::transform(&Block::place);
        std::ranges::set_difference(readsAhead() ? placesOf(lastParts) : larger, places, std::back_inserter(more));
        readBlocks(more, split, tracker);
      }
      read = found = 0;
      auto block = known.begin();
      for (int64_t place : larger) {
        while (block->place != place) ++block;
        read += block->docs;
        found += block->found;
      }
    }
    if (prefix && split.from == Reading::TYPED && firstPair && found > 0) boundPrefixChance(context, split, field, *prefix);
    if (judged || docs == 0) return;
    if (largest) {
      if (prefix && !tooFew(found, expectedIn(byChance.first, read)) && tooFew(found, expectedIn(byChance.second, read))) {
        resolveChance(context, split, *prefix, field);
      }
      if (tooFew(found, expectedIn(byChance.first, read))) refuse();
      judged = true;
    } else {
      judged = !tooFew(found, expectedIn(byChance.second, std::min(docs, lastParts * BLOCK)));
    }
  }
};

// What was chosen for a finished word by itself. The query cache keeps it, so that a request
// which has the word as well, as those for all letters typed behind it do, need not choose again.
// It holds it as long as it lives, and reads it in place.
class ChosenWord final : public FilterCache::Fact {
  // More documents of splits are not kept. They are read again where they are wanted.
  static constexpr size_t MAX_SPLIT_BYTES = 16 * 1024;

  struct Split {
    size_t spelling, field;
    std::span<const int32_t> upper;
    std::vector<std::shared_ptr<DocSet>> docs = {};
  };

  std::unique_ptr<std::byte[]> memory;
  size_t size = 0;
  Spellings::Edge edge;
  std::span<const Spellings::Known> bounds;  // of the word as typed, one for each group
  std::vector<Split> splits;

  // First only adds up the sizes.
  void copy(const Spellings::Edge& from, std::span<const Spellings::Known> words, bool measures) {
    size = 0;
    auto take = [&]<class T>(std::span<const T> values) -> std::span<const T> {
      static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);
      size_t at = (size + alignof(T) - 1) / alignof(T) * alignof(T);
      size = at + values.size_bytes();
      if (measures || values.empty()) return {};
      std::memcpy(memory.get() + at, values.data(), values.size_bytes());
      return std::span<const T>((const T*)(memory.get() + at), values.size());
    };
    auto text = [&](std::string_view s) {
      auto copied = take(std::span<const char>(s));
      return std::string_view(copied.data(), copied.size());
    };
    std::vector<Spelling> spellings(from.spellings.begin(), from.spellings.end());
    splits.clear();
    for (size_t i = 0; i < spellings.size(); i++) {
      Spelling& s = spellings[i];
      assert(s.prefixes.empty() && s.wholeDocFreq.empty() && !s.beside.any());
      s.term = text(s.term);
      s.second = text(s.second);
      if (!s.inner.empty()) {
        std::vector<std::string_view> inner(s.inner.begin(), s.inner.end());
        for (auto& term : inner) term = text(term);
        s.inner = take(std::span<const std::string_view>(inner));
      }
      s.positions = take(s.positions);
      s.docFreq = take(s.docFreq);
      s.unseen = take(s.unseen);
      for (size_t f = 0; f < s.counted.size(); f++) {
        if (!s.counted[f].upper.empty()) splits.push_back({i, f, take(s.counted[f].upper)});
      }
      s.counted = {};
    }
    edge = {.places = from.places, .candidates = from.candidates, .spellings = take(std::span<const Spelling>(spellings)),
            .correctionDocFreq = take(from.correctionDocFreq)};
    bounds = take(words);
  }

public:
  ChosenWord(const Spellings::Edge& from, std::span<const Spellings::Known> words) {
    copy(from, words, true);
    memory = std::make_unique_for_overwrite<std::byte[]>(size);
    copy(from, words, false);
    size += sizeof(*this) + splits.capacity() * sizeof(Split);
    size_t left = MAX_SPLIT_BYTES;
    for (Split& split : splits) {
      const auto& segments = from.spellings[split.spelling].counted[split.field].segments;
      split.docs.resize(segments.size());
      size += segments.size() * sizeof(split.docs[0]);
      for (size_t ord = 0; ord < segments.size(); ord++) {
        auto docs = segments[ord].docs.share();
        size_t bytes = docs ? docs->ramBytesUsed() : 0;
        if (!docs || bytes > left) continue;
        left -= bytes;
        size += bytes;
        split.docs[ord] = std::move(docs);
      }
    }
  }

  size_t ramBytesUsed() const override { return size; }
  std::span<const Spellings::Known> ofWords() const { return bounds; }

  // For a request. What it has read for a split in an earlier step stays with that.
  Spellings::Edge open(Query::Context& context, const Spellings::Edge* earlier) const {
    if (splits.empty()) return edge;
    auto spellings = context.pool.copy_span(edge.spellings);
    for (auto split = splits.begin(); split != splits.end();) {
      Spelling& s = spellings[split->spelling];
      auto next = std::ranges::find_if(split, splits.end(), [&](const Split& other) { return other.spelling != split->spelling; });
      if (earlier) {
        auto same = std::ranges::find_if(earlier->spellings, [&](const Spelling& e) {
          return e.kind == Spelling::Kind::SPLIT && e.group == s.group && e.term == s.term && e.second == s.second;
        });
        if (same != earlier->spellings.end()) {
          s.counted = same->counted;
          split = next;
          continue;
        }
      }
      auto counted = context.pool.make_span_zeroed<CountedSplit>(s.docFreq.size());
      for (; split != next; ++split) {
        size_t n = split->docs.size();
        std::span segments(arenaCreate<std::unique_ptr<CountedSplit::Segment[]>>(
            context.arena(), std::make_unique<CountedSplit::Segment[]>(n))->get(), n);
        for (size_t ord = 0; ord < n; ord++) if (split->docs[ord]) segments[ord].docs.borrow(split->docs[ord].get());
        counted[split->field] = {split->upper, segments};
      }
      s.counted = counted;
    }
    Spellings::Edge opened = edge;
    opened.spellings = spellings;
    return opened;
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
    bool staged = false;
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
    int always;  // edits
    int reach;
    bool protectDigits;
    std::optional<SimilarPattern> pattern;
  };

  struct Repairs {
    Search whole, beginning;
    SimilarTerms found;

    // What is similar as a whole is so as a beginning, too, so with the same edits one search
    // finds both. It does not add terms that begin with the word as it was typed.
    bool together() const { return whole.reach > 0 && whole.reach <= beginning.reach; }
  };

  Query::Context& context;
  const TypedWords& typed;
  SpellingChoice* choice;
  MemPool& pool;
  MemPool readers;  // of the dictionaries
  MemPool scratch;  // for one word
  Reading allowed;
  int64_t splittable;  // a word in more documents is not
  int64_t begunSplittable;  // the same for a beginning, into a word and a beginning
  int64_t commonSplitThreshold;
  int64_t likelyReads = 0;  // see TypedWords::Rules
  std::vector<Group> groups;
  MultiTermBudget& budget;
  Examined examined;
  using Form = std::pair<int32_t, std::string_view>;
  struct Beginning {
    Spelling spelling;
    size_t first, past;
  };
  std::map<Form, Beginning> beginnings;
  std::vector<PrefixFrequency> frequencies;
  bool hasDeletes;
  bool completionLimited = false;
  FilterKeyBuilder keyOfRules;  // for all words
  std::vector<std::pair<int32_t, const Word*>> longer;  // words of several places, by each of them

  // For explain.
  template <class... Args>
  void note(std::format_string<Args...> text, Args&&... args) const {
    auto* notes = context.planningContext().proofNotes;
    if (!notes) return;
    auto line = std::format(text, std::forward<Args>(args)...);
    if (!std::ranges::contains(*notes, line)) notes->push_back(std::move(line));
  }

  using NoEdits = TypedWords::NoEdits;

  static bool protects(NoEdits policy, NoEdits flag) {
    return ((uint8_t)policy & (uint8_t)flag) != 0;
  }

  static bool allowsCorrections(const Word& word, const TypedWords::Corrections& policy) {
    return !policy.off && !word.noEdit
        && (!protects(policy.noEdits, NoEdits::DIGIT_WORDS) || !hasDecimalDigit(word.form));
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
    std::vector<int64_t*> prices;
    for (const Word& word : unfinishedTail) {
      if (!word.unfinished) continue;
      auto [entry, fresh] = beginnings.try_emplace({word.group, word.form});
      if (!fresh) continue;
      auto freq = pool.make_span_zeroed<int64_t>(typed.fields.size());
      auto queries = pool.make_span_zeroed<MultiTermQuery*>(typed.fields.size());
      size_t first = frequencies.size();
      for (size_t f = 0; f < typed.fields.size(); f++) {
        if (typed.fields[f].group != word.group) continue;
        auto& prefix = *pool.make<PrefixQuery>(typed.fields[f].name, word.form);
#ifndef NDEBUG
        if (context.logicalValidationActive()) prefix.validateLogical(context.planningContext());
#endif
        queries[f] = &prefix;
        frequencies.push_back(prefix.declareFrequency(context));
        prices.push_back(&freq[f]);
      }
      entry->second = {{.term = word.form, .group = word.group, .kind = Spelling::Kind::COMPLETION,
                        .docFreq = freq, .prefixes = queries}, first, frequencies.size()};
    }
    completionLimited = !admit(frequencies);
    if (completionLimited) {
      warnLimit("the unfinished word was searched as finished because its completions exceed a multi-term limit");
    } else {
      for (size_t f = 0; f < frequencies.size(); ++f) *prices[f] = frequencies[f].estimate();
    }
  }

  bool admit(std::span<const PrefixFrequency> fields) {
    auto* before = std::exchange(context.limits.multiTermBudget, &budget);
    auto restore = scope_guard([&] { context.limits.multiTermBudget = before; });
    return PrefixFrequency::collect(fields);
  }

  bool atMost(Spellings::Presence& count, int64_t threshold) {
    if (count.lower > threshold) return false;
    if (count.upper <= threshold) return true;
    for (auto* term : count.terms) {
      if (term->lower <= threshold && term->upper > threshold) {
        const auto& word = *term->word;
        size_t group = (size_t)word.group;
        bool value = word.kind == Kind::VALUE;
        if (threshold == 0) {
          if (hasLiveTerm(group, word.form, value)) term->lower = 1;
          else term->upper = 0;
        } else {
          int64_t seen = liveFrequency(group, word.form, value, threshold + 1);
          term->lower = seen;
          if (seen <= threshold) term->upper = seen;
        }
      }
      count.lower = std::max(count.lower, term->lower);
      if (count.lower > threshold) return false;
    }
    for (auto* query : count.beginnings) {
      // The step that chose the typed beginning admitted it for this list.
      if (!query->declareFrequency(context).atMost(threshold)) {
        // Sampling must see the same dictionary bound in every step.
        count.lower = threshold + 1;
        return false;
      }
    }
    count.upper = threshold;
    return true;
  }

  // The live documents of the term, up to `enough`, where the counts tell. Otherwise its docs list has to be read.
  static std::optional<int32_t> liveByCounts(const Dictionary& dictionary, int64_t enough) {
    int32_t count = dictionary.terms->docFreq();
    if (!dictionary.deletes || count == 0 || count - dictionary.deletes >= enough) {
      return (int32_t)std::min<int64_t>(count, enough);
    }
    if (count == dictionary.segment.maxDoc()) return dictionary.segment.numLive();
    return {};
  }

  int32_t liveCount(Dictionary& dictionary, int64_t enough) {
    if (auto known = liveByCounts(dictionary, enough)) return *known;
    int32_t count = dictionary.terms->docFreq();
    const Segment& segment = dictionary.segment;
    const auto& live = *segment.liveDocSet();
    std::optional<ReadScope> loan;
    DocsOnlyEnum docs(dictionary.terms->singleDocsState(loan));
    ReadRequestPoll check;
    if (dictionary.deletes < std::min<int64_t>(count, enough)) {
      for (int32_t doc = 0; doc < segment.maxDoc();) {
        check();
        doc = (int32_t)live.bits().nextClearBit(doc);
        if (doc >= segment.maxDoc()) break;
        if (docs.docId() < doc) docs.advance(doc);
        if (docs.docId() == doc) --count;
        doc = docs.docId() + (docs.docId() == doc);
      }
      return count;
    }
    count = 0;
    for (int32_t doc; count < enough && (doc = docs.nextDoc()) != PostingsReader::END;) {
      check();
      count += live.get(doc);
    }
    return count;
  }

  bool hasLiveTerm(size_t group, std::string_view term, bool value = false) {
    return std::ranges::any_of(groups[group].dictionaries, [&](Dictionary& d) {
      return (d.words || value) && d.terms->seek(term)
          && context.hasLivePosting(d.segment, d.record, *d.terms, d.deletes);
    });
  }

  // Asks for docs lists that are not in memory, all at once and without waiting.
  class ListAdvice {
    ReadScope& scope;
    std::optional<ReadRound> round;

  public:
    explicit ListAdvice(ReadScope& scope) : scope(scope) {}
    // The list of the term that `terms` is at.
    void add(TermsEnum& terms) {
      auto range = terms.cachedDocsRange();
      if (!range || ReadAdvice::resident(*range)) return;
      if (!round) round.emplace(scope);
      round->advise(*range);
    }
    void submit() { if (round) round->submit(); }
  };

  void screenLiveTerms(size_t group, std::span<SimilarTerm> terms, ReadScope& scope) {
    struct Candidate {
      SimilarTerm* term;
      Dictionary* first = nullptr;
      int64_t ordinal = -1;
    };
    std::vector<Candidate> pending;
    ListAdvice advice(scope);
    auto& dictionaries = groups[group].dictionaries;
    for (auto& term : terms) {
      if (term.leastLive() != 0 || term.cheapestEdits() == SimilarTerm::NO_EDITS) continue;
      auto& candidate = pending.emplace_back(&term);
      pollReadRequest();
      try {
        for (auto& d : dictionaries) {
          if (!d.words || !d.terms->seek(term.term)) continue;
          candidate.first = &d;
          candidate.ordinal = d.terms->ord();
          if (d.terms->docFreq() <= d.deletes && d.deletes < d.segment.maxDoc()) advice.add(*d.terms);
          break;
        }
      } catch (const RequestInterrupted&) {
        throw;
      } catch (...) { /* Leave a failed advisory check to the original lookup. */ }
    }
    advice.submit();
    for (const auto& candidate : pending) {
      auto& term = *candidate.term;
      auto* first = candidate.first;
      bool found;
      if (!first) {
        found = hasLiveTerm(group, term.term);
      } else {
        first->terms->seekOrd(candidate.ordinal);
        found = context.hasLivePosting(first->segment, first->record, *first->terms, first->deletes)
            || std::any_of(first + 1, dictionaries.data() + dictionaries.size(), [&](Dictionary& d) {
              return d.words && d.terms->seek(term.term)
                  && context.hasLivePosting(d.segment, d.record, *d.terms, d.deletes);
            });
      }
      if (!found) term.edits = term.beginningEdits = SimilarTerm::NO_EDITS;
    }
  }

  int64_t liveFrequency(size_t group, std::string_view term, bool value = false,
                        int64_t enough = std::numeric_limits<int64_t>::max()) {
    auto guard = scratch.rewindScopeGuard();
    auto live = scratch.make_span_zeroed<int64_t>(typed.fields.size());
    if (auto* scope = hasDeletes && groups[group].staged ? currentReadScope() : nullptr) {
      // The counts below would wait for the list of each segment in each field.
      ListAdvice advice(*scope);
      for (Dictionary& d : groups[group].dictionaries) {
        try {
          if ((d.words || value) && d.terms->seek(term) && !liveByCounts(d, enough)) advice.add(*d.terms);
        } catch (const RequestInterrupted&) {
          throw;
        } catch (...) { /* The counts may end before they get to this one. */ }
      }
      advice.submit();
    }
    for (Dictionary& d : groups[group].dictionaries) {
      if (!(d.words || value) || !d.terms->seek(term)) continue;
      live[d.field] += liveCount(d, enough - live[d.field]);
      if (live[d.field] >= enough) return enough;
    }
    return most(live);
  }

  // The caller has already checked the raw upper bound in this field.
  bool commonHalf(size_t field, std::string_view term) {
    if (!hasDeletes) return true;
    int64_t live = 0;
    std::vector<Dictionary*> uncertain;
    for (Dictionary& d : groups[(size_t)typed.fields[field].group].dictionaries) {
      if (d.field != field || !d.words || !d.terms->seek(term)) continue;
      int32_t df = d.terms->docFreq();
      live += std::max(0, df - d.deletes);
      if (live > commonSplitThreshold) return true;
      if (d.deletes) uncertain.push_back(&d);
    }
    for (auto* d : uncertain) {
      int32_t lower = std::max(0, d->terms->docFreq() - d->deletes);
      live += liveCount(*d, commonSplitThreshold + 1 - live + lower) - lower;
      if (live > commonSplitThreshold) return true;
    }
    return false;
  }

  template <bool Synonym = false>
  Spelling lookUp(size_t group, std::string_view term, bool value, bool requireLive = true,
                  Spellings::TermPresence* presence = nullptr) {
    auto raw = scratch.make_span_zeroed<int64_t>(this->typed.fields.size());
    auto lower = presence ? scratch.make_span_zeroed<int64_t>(raw.size()) : std::span<int64_t>();
    bool witness = !hasDeletes || !requireLive;
    for (Dictionary& d : groups[group].dictionaries) {
      if constexpr (Synonym) if (!typed.synonyms->enabled[d.field]) continue;
      if (!(d.words || value) || !d.terms->seek(term)) continue;
      int32_t df = d.terms->docFreq();
      raw[d.field] += df;
      if (presence) lower[d.field] += std::max(0, df - d.deletes);
      if (!witness) witness = context.hasLivePosting(d.segment, d.record, *d.terms, d.deletes);
    }
    auto result = spell(group, term, raw);
    if (presence) {
      presence->lower = most(lower);
      presence->upper = result.count;
    }
    if (!witness) result.count = 0;
    return result;
  }

  std::span<const Spellings::SynonymOffer> findSynonyms() {
    std::vector<Spellings::SynonymOffer> offers;
    for (const auto& target : typed.synonyms->targets) {
      pollReadRequest();
      auto restore = scratch.rewindScopeGuard();
      auto& dictionaries = groups[(size_t)target.group].dictionaries;
      const bool explain = !target.entryLabel.empty() && context.planningContext().proofNotes;
      std::string from, to;
      if (explain) {
        for (auto term : target.source) {
          if (!from.empty()) from += ' ';
          from += term;
        }
        for (size_t i = 0; i < target.target.size(); ++i) {
          if (i > 0) to += ' ';
          to += target.target[i];
          if (!target.positions.empty()) to += std::format("@{}", target.positions[i]);
        }
      }
      static constexpr std::string_view none = " (no live document)";
      auto report = [&](size_t f, std::string_view status) {
        if (typed.fields[f].group != target.group || !typed.synonyms->enabled[f]) return;
        note("instant_query synonyms: {} for '{}' at [{}..{}) in '{}': '{}'{}", target.entryLabel, from,
             target.first, target.end, typed.fields[f].name, to, status);
      };
      // Configured terms are exact seeks, as for the typed words.
      Spelling s = lookUp<true>((size_t)target.group, target.target.front(), true);
      if (s.count == 0) {
        if (explain) for (size_t f = 0; f < typed.fields.size(); ++f) report(f, none);
        continue;
      }
      s.kind = Spelling::Kind::SYNONYM;
      s.synonymSource = target.source;
      s.discount = (float)(target.weight * typed.rules.factors.synonyms);
      if (target.target.size() == 1) {
        if (explain) {
          for (size_t f = 0; f < typed.fields.size(); ++f) {
            bool present = s.docFreq[f] > 0 && std::ranges::any_of(dictionaries, [&](Dictionary& d) {
              return d.field == f && d.terms->seek(s.term)
                  && context.hasLivePosting(d.segment, d.record, *d.terms, d.deletes);
            });
            report(f, present ? "" : none);
          }
        }
        s.docFreq = pool.copy_span(s.docFreq);
      } else {
        s.second = target.target.back();
        s.inner = target.target.subspan(1, target.target.size() - 2);
        s.positions = target.positions;
        auto freq = pool.make_span_zeroed<int64_t>(typed.fields.size());
        auto unseen = pool.make_span_zeroed<bool>(typed.fields.size());
        auto counted = pool.make_span_zeroed<CountedSplit>(typed.fields.size());
        for (size_t f = 0; f < freq.size(); ++f) {
          // A field without positions cannot verify a phrase. Other fields can
          // still supply the target.
          if (s.docFreq[f] == 0 || std::ranges::none_of(dictionaries, [&](const Dictionary& d) {
                return d.field == f && FieldType::hasPositions(d.record.flags);
              })) {
            if (explain) report(f, none);
            continue;
          }
          int64_t parts = 16 * splitParts();
          PairCount count(scratch, s.docFreq[f], parts, false);
          count.readSample(context, s, typed.fields[f].name, parts, nullptr);
          if (explain) {
            report(f, count.least() > 0 ? "" : count.most() == 0 ? none
                : " (not seen in the sample: the typed word may still be corrected)");
          }
          if (count.most() == 0) continue;
          freq[f] = count.estimate();
          unseen[f] = freq[f] == 0;
          counted[f] = count.counted(context, nullptr);
        }
        if (std::ranges::none_of(counted, [](const auto& field) { return !field.upper.empty(); })) continue;
        s.docFreq = freq;
        s.unseen = unseen;
        s.counted = counted;
        s.count = most(freq);
      }
      offers.push_back({target.first, target.end, s});
    }
    return pool.copy_span(std::span(offers));
  }

  // Edges already group together alternatives over one interval. Keep that
  // invariant for the one-place counting and scoring paths as well.
  void mergeSynonyms(std::vector<Edge>& edges, std::span<const Spellings::SynonymOffer> offers) {
    auto key = [](int32_t first, int32_t end) { return std::pair(end, end - first); };
    auto same = [&](const auto& a, const auto& b) { return a.first == b.first && a.end == b.end; };
    std::vector<Edge> merged;
    auto edge = edges.begin();
    for (auto here : offers | std::views::chunk_by(same)) {
      auto where = key(here.front().first, here.front().end);
      while (edge != edges.end() && key(edge->first, edge->end()) < where) merged.push_back(*edge++);
      auto& to = merged.emplace_back(edge != edges.end() && key(edge->first, edge->end()) == where
          ? *edge++ : Edge{.first = here.front().first, .places = where.second});
      auto spellings = pool.make_span<Spelling>(to.spellings.size() + here.size());
      auto tail = std::ranges::copy(to.spellings, spellings.begin()).out;
      std::ranges::transform(here, tail, &Spellings::SynonymOffer::spelling);
      to.spellings = spellings;
    }
    merged.append_range(std::ranges::subrange(edge, edges.end()));
    edges = std::move(merged);
  }

  // Pairs share their evidence wherever the analysis offers the same halves.
  // Each group chooses by that count, with the leftmost of equals first.
  using Rank = std::pair<int64_t, int64_t>;
  using SplitCompetition = std::function_ref<bool(int64_t)>;
  enum class SplitPrice { SPACING, FREE, BEATS_CORRECTIONS };

  struct Split {
    struct Use {
      size_t site;
      int64_t order;
      size_t first, end;  // in counts (and in prefixes for a begun split)
    };

    Spelling spelling;
    std::vector<std::pair<size_t, PairCount>> counts;
    std::vector<PrefixFrequency> prefixes;
    std::vector<Use> uses;
    std::vector<size_t> common;  // fields in which both halves are
    bool begun = false;

    auto fields(const Use& use) const {
      return std::span(counts).subspan(use.first, use.end - use.first);
    }

    int64_t largest(int64_t (PairCount::*count)() const) const {
      int64_t n = 0;
      for (const auto& [field, of] : counts) n = std::max(n, (of.*count)());
      return n;
    }

    auto inCommonFields() {
      return counts | std::views::filter([this](const auto& f) { return std::ranges::contains(common, f.first); })
          | std::views::values;
    }

    bool supports(const Use& use, int64_t (PairCount::*count)() const) const {
      return uses.size() == 1 || std::ranges::any_of(fields(use), [=](const auto& f) {
        return (f.second.*count)() > 0;
      });
    }

    auto bestField(int64_t (PairCount::*count)() const) const {
      return std::ranges::max_element(counts, {}, [=](const auto& f) {
        return Rank{(f.second.*count)(), -(int64_t)f.first};
      });
    }

    // With more documents than each word one edit away it is the nearest spelling, and they cost more
    // than it. If its words meet by accident, it is free as they are.
    static SplitPrice priceWith(PairCount::Evidence evidence, SplitCompetition beatsCorrections) {
      if (beatsCorrections(evidence.count)) return evidence.byAccident ? SplitPrice::FREE : SplitPrice::BEATS_CORRECTIONS;
      return evidence.tenfold ? SplitPrice::FREE : SplitPrice::SPACING;
    }

    std::optional<SplitPrice> priceFromBounds(SplitCompetition beatsCorrections) const {
      auto best = bestField(&PairCount::least);
      Rank floor{best->second.least(), -(int64_t)best->first};
      for (auto f = counts.begin(); f != counts.end(); ++f) {
        if (f != best && Rank{f->second.most(), -(int64_t)f->first} > floor) return std::nullopt;
      }
      auto low = priceWith(best->second.lowerEvidence(), beatsCorrections);
      if (low == SplitPrice::BEATS_CORRECTIONS || low == priceWith(best->second.upperEvidence(), beatsCorrections)) return low;
      return std::nullopt;
    }
  };

  struct Splits {
    struct Site {
      size_t at;
      int32_t group;
      bool atCaret;
      std::optional<Spelling> chosen = {};
    };

    std::vector<Site> sites = {};  // in the order of each group's spellings
    std::vector<Split> pairs = {};
  };

  int64_t splitParts() const {
    return std::max<int64_t>(typed.rules.splitSample / PairCount::BLOCK / 16, 1);
  }

  void collectSplits(Splits& splits, const Word& word, size_t at, int64_t lower, bool present, Reading from,
                     std::function_ref<bool(int64_t)> atMost, bool multipleGroups, bool begun) {
    const auto group = (size_t)word.group;
    const auto site = splits.sites.size();
    const auto last = 16 * splitParts();
    const int64_t limit = begun ? begunSplittable : splittable;
    if (lower > limit) return;
    int64_t order = 0;
    for (auto [before, behind] : halvesOf(copy(word.form))) {
      --order;
      Reading splitFrom = joinsThousands(before, behind) ? Reading::SPACING : from;
      if (splitFrom > allowed) continue;
      if (begun && fuzzy_units::count(behind) < 2) continue;
      auto left = lookUp(group, before, false);
      if (left.count == 0 || (!multipleGroups && left.count < lower)) continue;
      Split split{.spelling = {.term = before, .second = behind, .kind = Spelling::Kind::SPLIT, .from = splitFrom,
                               .spacing = 1},
                  .counts = {}, .prefixes = {}, .uses = {}, .common = {}, .begun = begun};
      if (begun) {
        if (!atMost(limit)) return;
        for (size_t f = 0; f < left.docFreq.size(); f++) {
          if (left.docFreq[f] == 0) continue;
          split.counts.push_back({f, PairCount(scratch, left.docFreq[f], last, present)});
        }
      } else {
        Spelling right = lookUp(group, behind, false);
        if (right.count == 0) continue;
        if (!atMost(limit)) return;
        for (size_t f = 0; f < left.docFreq.size(); f++) {
          int64_t docs = std::min(left.docFreq[f], right.docFreq[f]);
          if (present && docs > commonSplitThreshold && commonHalf(f, before) && commonHalf(f, behind)) split.common.push_back(f);
          if (docs > 0) split.counts.push_back({f, PairCount(scratch, docs, last, present)});
        }
      }
      if (split.counts.empty()) continue;
      if (site == splits.sites.size()) splits.sites.emplace_back(at, word.group, word.unfinished && !completionLimited);
      if (site > 0) {
        auto same = std::ranges::find_if(splits.pairs, [&](const Split& other) {
          return other.begun == begun && other.spelling.term == before && other.spelling.second == behind;
        });
        if (same != splits.pairs.end()) {
          same->uses.push_back({site, order, same->counts.size(), same->counts.size() + split.counts.size()});
          same->counts.append_range(split.counts | std::views::as_rvalue);
          same->common.append_range(split.common);
          continue;
        }
      }
      split.uses.push_back({site, order, 0, split.counts.size()});
      splits.pairs.push_back(std::move(split));
    }
  }

  void admitSplit(Split& split) {
    if (!split.begun) return;
    size_t next = 0;
    auto kept = split.uses.begin();
    for (auto use : split.uses) {
      std::vector<PrefixFrequency> prefixes;
      for (auto& [f, _] : split.fields(use)) {
        auto* query = pool.make<PrefixQuery>(typed.fields[f].name, split.spelling.second);
#ifndef NDEBUG
        if (context.logicalValidationActive()) query->validateLogical(context.planningContext());
#endif
        prefixes.push_back(query->declareFrequency(context));
      }
      if (!admit(prefixes)) {
        warnLimit("an unfinished split was skipped because its completions exceed a multi-term limit");
        continue;
      }
      size_t first = next;
      for (size_t i = use.first; i < use.end; ++i, ++next) {
        if (next != i) split.counts[next] = std::move(split.counts[i]);
      }
      *kept++ = {use.site, use.order, first, next};
      split.prefixes.append_range(prefixes);
    }
    split.counts.erase(split.counts.begin() + (ptrdiff_t)next, split.counts.end());
    split.uses.erase(kept, split.uses.end());
  }

  bool chooseSplits(Splits& splits, int64_t lower, std::function_ref<bool(int64_t)> atMost,
                    SplitCompetition beatsCorrections) {
    if (splits.pairs.empty()) return false;
    static constexpr int64_t FEW = 16;  // too few to estimate a frequency from
    const Rank minimum{std::max<int64_t>(lower, 1), std::numeric_limits<int64_t>::min()};
    const int64_t ratio = typed.rules.commonSplitRatio;
    const double needed = (double)minimum.first * (double)ratio;
    std::vector<Rank> enough(splits.sites.size(), minimum);
    auto canWin = [&](const Split& split) {
      auto upper = split.largest(&PairCount::most);
      return std::ranges::any_of(split.uses, [&](const Split::Use& use) {
        return Rank{upper, use.order} >= enough[use.site] && split.supports(use, &PairCount::most);
      });
    };

    // Whether a field in which not both halves are common can have the split.
    auto inOtherFields = [](const Split& split) {
      return std::ranges::any_of(split.counts, [&](const auto& f) {
        return !std::ranges::contains(split.common, f.first) && f.second.most() > 0;
      });
    };

    // Both halves are now grouped wherever the same pair is offered.
    for (auto& split : splits.pairs) if (canWin(split)) admitSplit(split);

    const int64_t first = splitParts(), last = 16 * first;
    for (int64_t parts = first; parts <= last; parts *= 4) {
      std::erase_if(splits.pairs, [&](const Split& split) { return !canWin(split); });
      if (splits.pairs.empty()) return false;
      size_t finished = (size_t)std::ranges::count(splits.pairs, false, &Split::begun);
      std::ranges::sort(splits.pairs, std::ranges::greater(), [](const Split& split) {
        return Rank{split.largest(&PairCount::most), split.uses.front().order};
      });
      for (Split& split : splits.pairs) {
        if (!canWin(split)) continue;
        bool begun = split.begun;
        bool certain = (begun ? splits.pairs.size() - finished : finished) == 1
            && split.largest(&PairCount::least) >= minimum.first;
        bool priced = split.spelling.from != Reading::TYPED
            || (certain && split.priceFromBounds(beatsCorrections).has_value());
        bool batch = !begun && context.topReader.hasCachedBaseImages();
        boost::container::small_vector<PairCount::SampleField, 2> fields;
        for (size_t i = 0; i < split.counts.size(); i++) {
          auto& [f, count] = split.counts[i];
          if (split.common.empty() && certain && priced && count.least() >= FEW && !count.countsAll()) continue;
          if (batch) fields.push_back({&count, typed.fields[f].name});
          else count.readSample(context, split.spelling, typed.fields[f].name, parts,
                                begun ? &split.prefixes[i] : nullptr);
        }
        if (!fields.empty()) {
          PairCount::open(context, split.spelling, fields);
          for (auto [count, field] : fields) count->sample(context, split.spelling, field, parts, nullptr);
        }
        // The first sample can show that no field has the pair often enough. Then it also says enough
        // to rank it against the other divisions, if any field has a match. Where other fields can have
        // the split, the common ones are evidence for them: so each must have enough matches to count,
        // or clearly fewer than chance predicts.
        if (!split.common.empty() && parts == first && split.largest(&PairCount::estimate) > 0
            && std::ranges::none_of(split.counts | std::views::values, [&](const PairCount& count) {
              return count.countsAll() ? count.most() / ratio >= minimum.first : count.canReach(needed);
            })
            && (!inOtherFields(split) || std::ranges::all_of(split.inCommonFields(), [](const PairCount& count) {
              return count.countsAll() || count.least() >= FEW || count.fewerThanChance();
            }))) {
          for (auto& count : split.inCommonFields()) if (!count.countsAll()) count.settle();
        }
        int64_t n = split.largest(&PairCount::least);
        if (n == 0) continue;
        for (const auto& use : split.uses) {
          // Another group can establish the rank, but cannot establish that
          // this group has any match from which to raise its floor.
          if (split.supports(use, &PairCount::least)) enough[use.site] = std::max(enough[use.site], Rank{n, use.order});
        }
      }
    }

    struct Winner { const Split* split; Rank rank; };
    std::vector<Winner> winners(splits.sites.size(), {nullptr, minimum});
    for (const auto& split : splits.pairs) {
      int64_t n = split.largest(&PairCount::estimate);
      for (const auto& use : split.uses) {
        Rank rank{n, use.order};
        if (rank >= enough[use.site] && rank > winners[use.site].rank && split.supports(use, &PairCount::most)) {
          winners[use.site] = {&split, rank};
        }
      }
    }

    bool wins = false;
    for (auto& split : splits.pairs) {
      auto selected = [&](const Split::Use& use) { return winners[use.site].split == &split; };
      if (!std::ranges::any_of(split.uses, selected)) continue;
      int64_t n = split.largest(&PairCount::estimate);
      if (!atMost(n)) continue;
      if (!split.common.empty() && !atMost(n / ratio)) {
        const auto letters = std::max(fuzzy_units::count(split.spelling.term), fuzzy_units::count(split.spelling.second));
        if ((int64_t)letters < typed.rules.commonSplitLetters || !inOtherFields(split)) continue;
        for (auto& count : split.inCommonFields()) count.refuse();
        n = split.largest(&PairCount::estimate);
      }
      if (split.spelling.from == Reading::TYPED) {
        auto price = split.priceFromBounds(beatsCorrections);
        if (!price) {
          // At the sample limit, layout can change the estimated best field
          // or its observed rate. Full counts use reader totals.
          size_t i = (size_t)(split.bestField(&PairCount::estimate) - split.counts.begin());
          auto& [f, best] = split.counts[i];
          price = Split::priceWith(best.sampleEvidence(), beatsCorrections);
          if (split.begun && *price != Split::priceWith(best.sampleUpperEvidence(), beatsCorrections)) {
            best.resolveChance(context, split.spelling, split.prefixes[i], typed.fields[f].name);
            price = Split::priceWith(best.sampleEvidence(), beatsCorrections);
          }
        }
        wins |= *price == SplitPrice::BEATS_CORRECTIONS;
        if (*price == SplitPrice::SPACING) {
          if (allowed == Reading::TYPED) continue;
          split.spelling.from = Reading::SPACING;
        }
      }

      for (const auto& use : split.uses) {
        if (!selected(use) || !split.supports(use, &PairCount::most)) continue;
        auto& site = splits.sites[use.site];
        auto docFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
        auto unseen = pool.make_span_zeroed<bool>(typed.fields.size());
        auto counted = pool.make_span_zeroed<CountedSplit>(typed.fields.size());
        for (size_t i = use.first; i < use.end; i++) {
          auto& [f, count] = split.counts[i];
          docFreq[f] = count.estimate();
          unseen[f] = docFreq[f] == 0 && count.most() > 0;
          if (docFreq[f] > 0 || unseen[f]) {
            counted[f] = count.counted(context, split.begun ? &split.prefixes[i] : nullptr);
          }
        }
        Spelling spelling = split.spelling;
        spelling.group = site.group;
        spelling.atCaret = site.atCaret;
        spelling.docFreq = docFreq;
        spelling.unseen = unseen;
        spelling.count = n;
        spelling.begun = split.begun;
        spelling.counted = counted;
        site.chosen = spelling;
      }
    }
    return wins;
  }

  Spelling spell(size_t group, const SimilarTerm& found) {
    auto docFreq = scratch.make_span<int64_t>(found.stats.size());
    std::ranges::transform(found.stats, docFreq.begin(), &Similarity::TermStats::docFreq);
    auto result = spell(group, found.term, docFreq);
    result.count = found.count();
    return result;
  }

  static std::optional<int> editsOf(const SimilarPattern& pattern, bool protectDigits, std::string_view term) {
    return protectDigits && (hasDecimalDigit(pattern.getText()) || hasDecimalDigit(term))
        ? digitPreservingEdits(pattern, term) : pattern.edits(term);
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
  bool run(Repairs& repairs, size_t group) {
    const bool together = repairs.together();
    return (together || run<false>(repairs.whole, group, repairs.found, nullptr))
        && run<true>(repairs.beginning, group, repairs.found, together ? &repairs.whole : nullptr);
  }

  template<bool Beginning>
  bool run(const Search& search, size_t group, SimilarTerms& found, const Search* whole) {
    if (search.reach == 0) return true;
    auto editsOfAll = [&](std::string_view term) {
      return editsOf(*whole->pattern, whole->protectDigits, term).value_or(SimilarTerm::NO_EDITS);
    };
    const std::function_ref<int(std::string_view)> edits = editsOfAll;
    for (Dictionary& d : groups[group].dictionaries) {
      if (!d.words) continue;
      if (!visitDictionary(d, *search.pattern, search.protectDigits, [&](const SimilarRange& range) {
            if (range.edits != 0) found.add<Beginning>(*d.terms, range, d.field, d.deletes, whole ? &edits : nullptr);
          })) {
        return false;
      }
    }
    return true;
  }

  // Each form scores as at least as frequent as `least` in the fields that have it.
  void addMarks(const Repairs& repairs, const Word& word, const std::vector<std::string>& forms, Reading from,
                std::span<const int64_t> least, std::vector<Spelling>& spellings) {
    auto group = (size_t)word.group;
    bool fromThousands = groupedThousands(word.form);
    for (const std::string& form : forms) {
      // Most forms are one edit away, so a search has already met them.
      const auto& search = repairs.whole;
      const SimilarTerm* near = repairs.found.find(form);
      if (near == nullptr && search.pattern && !search.protectDigits && search.pattern->edits(form)
          && !(repairs.together() && form.starts_with(word.form))) continue;
      Spelling s = near != nullptr ? spell(group, *near) : lookUp(group, form, false);
      if (s.count == 0 || (hasDeletes && near && near->leastLive() == 0 && !hasLiveTerm(group, form))) continue;
      s.kind = Spelling::Kind::MARK;
      s.spacing = 1;
      s.from = fromThousands || groupedThousands(form) ? std::max(from, Reading::SPACING) : from;
      if (s.from > allowed) continue;
      if (!least.empty()) {
        auto raised = scratch.make_span<int64_t>(least.size());
        std::ranges::transform(s.docFreq, least, raised.begin(), [](int64_t own, int64_t other) {
          return own == 0 ? 0 : std::max(own, other);
        });
        s.docFreq = raised;
      }
      add(spellings, s);
    }
  }

  Search search(const Word& word, bool beginning, bool allowedHere, std::function_ref<bool(int64_t)> atMost) {
    const auto& policy = typed.corrections((size_t)word.group);
    int always = 0, reach = 0;
    if (word.kind == Kind::TYPED && allowedHere && whole(word) && allowsCorrections(word, policy)) {
      int letters = fuzzy_units::count(word.form) - (beginning && !policy.lengths);
      always = editsFrom(letters, policy.lengths.value_or(std::pair(5, 9)));
      reach = policy.lengths ? always : editsFrom(letters, {4, 7});
      if (reach > always && typed.rules.common > 0
          && !atMost(groups[(size_t)word.group].mostDocuments / typed.rules.common)) reach = always;
    }
    Search result{always, reach, protects(policy.noEdits, NoEdits::DIGITS), {}};
    if (reach) {
      int exact = protects(policy.noEdits, NoEdits::FIRST_LETTER) ? 1 : 0;
      result.pattern.emplace(word.form, reach, beginning, true, exact);
    }
    return result;
  }

  void screen(Repairs& repairs, const Word& word, const std::vector<std::string>& marks,
              std::function_ref<bool(int64_t)> atMost, std::function_ref<int64_t()> upperBound) {
    if (repairs.found.all().empty()) return;
    std::string_view shorter = repairs.beginning.reach > 0
        ? word.form.substr(0, fuzzy_units::prefixBytes(word.form, fuzzy_units::count(word.form) - 1)) : std::string_view{};
    size_t group = (size_t)word.group;
    int64_t common = typed.rules.common;
    auto* adviceScope = hasDeletes && groups[group].staged ? currentReadScope() : nullptr;
    for (auto& term : repairs.found.all()) {
      if ((word.unfinished && !completionLimited && term.term.starts_with(word.form))
          || std::binary_search(marks.begin(), marks.end(), term.term, std::less<>{})) {
        term.edits = term.beginningEdits = SimilarTerm::NO_EDITS;
        continue;
      }
      if (term.term == shorter) term.beginningEdits = std::max(2, term.beginningEdits);
      int64_t lower = term.leastLive();
      bool commonEnough = true;
      if (common > 0 && ((term.edits <= repairs.whole.reach && term.edits > repairs.whole.always)
          || (term.beginningEdits <= repairs.beginning.reach && term.beginningEdits > repairs.beginning.always))
          && !atMost(lower / common)) {
        commonEnough = atMost(term.count() / common)
            && atMost(liveFrequency(group, term.term, false, upperBound() * common) / common);
      }
      auto allowed = [&](const Search& search, int edits) {
        return edits <= search.reach && (edits <= search.always || commonEnough);
      };
      if (!allowed(repairs.whole, term.edits)) term.edits = SimilarTerm::NO_EDITS;
      if (!allowed(repairs.beginning, term.beginningEdits)) term.beginningEdits = SimilarTerm::NO_EDITS;
      if (!adviceScope && lower == 0 && term.cheapestEdits() != SimilarTerm::NO_EDITS && !hasLiveTerm(group, term.term)) {
        term.edits = term.beginningEdits = SimilarTerm::NO_EDITS;
      }
    }
    if (adviceScope) screenLiveTerms(group, repairs.found.all(), *adviceScope);
  }

  struct CorrectionCut {
    std::span<SimilarTerm> terms;
    std::span<SimilarTerm> beginnings;
    size_t candidates;
  };

  static CorrectionCut cutCorrections(std::span<SimilarTerm> terms, bool reserveBeginnings = false) {
    int nearest = SimilarTerm::NO_EDITS;
    for (const auto& term : terms) {
      if (term.asBeginning() && (!reserveBeginnings || term.edits == SimilarTerm::NO_EDITS)) {
        nearest = std::min(nearest, term.beginningEdits);
      }
    }
    auto begins = [&](const SimilarTerm& term) {
      return term.asBeginning() && term.beginningEdits == nearest
          && (!reserveBeginnings || term.edits == SimilarTerm::NO_EDITS);
    };
    auto distance = [&](const SimilarTerm& term) { return begins(term) ? term.beginningEdits : term.edits; };
    auto eligible = std::ranges::partition(terms, [&](const SimilarTerm& term) {
      return distance(term) != SimilarTerm::NO_EDITS;
    }).begin();
    auto available = std::span(terms.begin(), eligible);
    auto chosen = available.first(std::min(available.size(), Spellings::MAX_CORRECTIONS));
    std::partial_sort(available.begin(), chosen.end(), available.end(), [&](const SimilarTerm& a, const SimilarTerm& b) {
      if (int x = distance(a), y = distance(b); x != y) return x < y;
      return std::pair(-a.count(), a.term) < std::pair(-b.count(), b.term);
    });
    return {chosen, std::span(chosen.begin(), std::ranges::partition(chosen, begins).begin()), available.size()};
  }

  bool roomForUnion(size_t group, std::span<const SimilarTerm> terms) const {
    const auto& limits = budget.getLimits();
    if (terms.size() > (size_t)budget.maxExpansions()) return false;
    // ExplicitTermsEnum visits at most a hit and one neighbor per name per dictionary.
    if (limits.maxTermsExamined > 0 && (int64_t)(2 * terms.size() * groups[group].dictionaries.size())
        > budget.remainingTerms()) return false;
    if (limits.maxPostings == 0) return true;
    int64_t postings = 0;
    for (const auto& term : terms) for (const auto& stats : term.stats) postings += stats.docFreq;
    return postings <= budget.remainingPostings();
  }

  bool addCorrectedBeginning(const Spelling& written, std::span<const SimilarTerm> terms, Reading from,
                             std::vector<Spelling>& spellings) {
    if (terms.empty()) return false;
    auto names = pool.make_span<std::string_view>(terms.size());
    auto queries = pool.make_span_zeroed<MultiTermQuery*>(typed.fields.size());
    auto prices = pool.make_span_zeroed<int64_t>(typed.fields.size());
    int64_t count = 0;
    for (size_t t = 0; t < terms.size(); t++) {
      names[t] = copy(terms[t].term);
      count = std::max(count, terms[t].count());
      for (size_t f = 0; f < prices.size(); f++) prices[f] = std::max(prices[f], terms[t].stats[f].docFreq);
    }
    std::ranges::sort(names);
    std::vector<PrefixFrequency> unions;
    for (size_t f = 0; f < prices.size(); f++) {
      if (!prices[f]) continue;
      auto& set = *pool.make<TermInSetQuery>(typed.fields[f].name, names);
#ifndef NDEBUG
      if (context.logicalValidationActive()) set.validateLogical(context.planningContext());
#endif
      queries[f] = &set;
      unions.push_back(set.declareFrequency(context));
      if (from == Reading::CORRECTED && written.docFreq[f]) prices[f] = written.docFreq[f];
    }
    if (!admit(unions)) {
      warnScanLimit(written.term);
      return false;
    }
    spellings.push_back({.term = written.term, .group = written.group, .kind = Spelling::Kind::COMPLETION,
                         .from = from, .edits = terms.front().beginningEdits,
                         .count = count, .docFreq = prices, .prefixes = queries});
    return true;
  }

  // A typed word in the text around it.
  struct InText {
    const Word* word;
    size_t edge;
    std::span<const int64_t> docFreq;  // by field, 0 for those of other groups
    std::vector<const InText*> before = {}, behind = {};  // in the same group
  };

  // Two words side by side in a field.
  struct Pair {
    size_t field;
    Spelling words;  // like a split
    PairCount count;
  };

  void readSample(Pair& pair, int64_t parts) {
    likelyReads -= pair.count.docsRead();
    pair.count.readSample(context, pair.words, typed.fields[pair.field].name, parts, nullptr);
    likelyReads += pair.count.docsRead();
  }

  // Of a term in the place of `at` and each neighbor, those that `least` documents can have.
  void addPairs(std::vector<Pair>& pairs, const InText& at, std::string_view term, std::span<const int64_t> docFreq,
                int64_t least) {
    auto add = [&](std::string_view first, std::string_view second, const InText& neighbor) {
      for (size_t f = 0; f < docFreq.size(); f++) {
        int64_t docs = std::min(docFreq[f], neighbor.docFreq[f]);
        if (docs < least) continue;
        pairs.push_back({f, {.term = first, .second = second, .kind = Spelling::Kind::SPLIT},
                         PairCount(scratch, docs, 16 * splitParts(), false)});
      }
    };
    for (const auto* neighbor : at.before) add(neighbor->word->form, term, *neighbor);
    for (const auto* neighbor : at.behind) add(term, neighbor->word->form, *neighbor);
  }

  // Takes the corrections of one place that are likely for what was meant, as the list had
  // nothing for what was typed (see Rules::likelyFree). `words` are those of the place.
  void freeLikely(std::span<const InText> words, Edge& edge) {
    auto pays = [](const Spelling& s) {
      return s.kind == Spelling::Kind::CORRECTION && s.from == Reading::CORRECTED && !s.atCaret;
    };
    // The same term may be in several groups, and is judged once.
    std::map<std::string_view, std::vector<std::pair<const InText*, const Spelling*>>> terms;
    int64_t highest = 0;  // documents that may have any of them beside a neighbor
    for (const auto& s : edge.spellings) {
      if (!pays(s)) continue;
      const auto& at = *std::ranges::find_if(words, [&](const auto& at) { return at.word->group == s.group; });
      terms[s.term].emplace_back(&at, &s);
      for (const auto* neighbors : {&at.before, &at.behind}) {
        for (const auto* neighbor : *neighbors) {
          for (size_t f = 0; f < s.docFreq.size(); f++) highest = std::max(highest, std::min(s.docFreq[f], neighbor->docFreq[f]));
        }
      }
    }
    auto exhausted = [&] { return likelyReads >= typed.rules.likelyReads; };
    if (highest == 0 || exhausted()) return;

    static constexpr int64_t MANY = 10;
    auto enough = [](int64_t asTyped) { return std::max<int64_t>(MANY * asTyped, 1); };
    auto guard = scratch.rewindScopeGuard();
    std::vector<Pair> typedPairs;
    for (const auto& at : words) addPairs(typedPairs, at, at.word->form, at.docFreq, 1);
    std::set<std::string_view> proven;
    // The first sample rules out nearly all of them, the largest one confirms the others.
    const int64_t first = splitParts();
    for (int64_t parts : {first, 16 * first}) {
      int64_t least = 0, most = 0, estimate = 0;  // of the word as typed
      for (auto& pair : typedPairs) {
        if (pair.count.least() < pair.count.most()) readSample(pair, parts);
        least = std::max(least, pair.count.least());
        most = std::max(most, pair.count.most());
        estimate = std::max(estimate, pair.count.estimate());
        if (MANY * least > highest) return;
      }
      auto likely = [&](std::string_view term, const auto& offers) {
        pollReadRequest();
        auto guard = scratch.rewindScopeGuard();
        std::vector<Pair> pairs;
        for (auto [at, s] : offers) addPairs(pairs, *at, term, s->docFreq, enough(least));
        for (auto& pair : pairs) pair.count.open(context, pair.words, typed.fields[pair.field].name);
        std::erase_if(pairs, [&](const Pair& pair) {
          return pair.count.most() < enough(least) || !pair.count.upperEvidence().tenfold;
        });
        // The rare neighbors say the most and take the least time. Beside a frequent one ten times
        // chance is a large part of the documents, and a few blocks show that it is out of reach.
        std::ranges::stable_sort(pairs, {}, [](const Pair& pair) { return pair.count.expected(); });
        bool estimated = false;
        for (auto& pair : pairs) {
          const double needed = std::max((double)enough(least), (double)MANY * pair.count.expected());
          int64_t part = parts;
          for (int i = 0; i < 2 && part % 4 == 0; i++) part /= 4;
          for (;; part *= 4) {
            readSample(pair, part);
            if (pair.count.least() >= enough(most) && pair.count.lowerEvidence().tenfold) return proven.insert(term).second;
            if (part == parts || !pair.count.canReach(needed)) break;
          }
          estimated |= pair.count.canReach(needed) && pair.count.estimate() >= enough(estimate)
              && pair.count.sampleEvidence().tenfold && (parts == first || pair.count.least() >= MANY);
        }
        return estimated;
      };
      for (auto term = terms.begin(); term != terms.end();) {
        if (proven.contains(term->first) || (!exhausted() && likely(term->first, term->second))) ++term;
        else term = terms.erase(term);
      }
      if (proven.size() == terms.size()) break;
    }
    if (terms.empty()) return;
    auto spellings = pool.make_span<Spelling>(edge.spellings.size());
    std::ranges::copy(edge.spellings, spellings.begin());
    for (auto& s : spellings) if (pays(s) && terms.contains(s.term)) s.from = Reading::TYPED;
    edge.spellings = spellings;
  }

  std::tuple<int32_t, int32_t, bool> placesOf(const Word* word) const {
    return {word->end(), word->places, overPoint(*word)};
  }

  // The typed words of all places, in the order of the edges. A neighbor at the caret counts as
  // if it ended there: a beginning would be a range of terms to read for every pair.
  std::vector<InText> inText(std::span<const Word* const> words, std::span<const Edge> edges) {
    std::vector<InText> all;
    std::vector<std::vector<const InText*>> starting(typed.places.size() + 1), ending(starting.size());
    all.reserve(words.size());
    size_t edge = 0;
    for (size_t w = 0; w < words.size(); w++) {
      const Word* word = words[w];
      edge += w > 0 && placesOf(words[w - 1]) != placesOf(word);
      if (word->kind != Kind::TYPED) continue;
      auto docFreq = word->unfinished ? lookUp((size_t)word->group, word->form, false, false).docFreq
          : std::ranges::find(edges[edge].spellings, word->group, &Spelling::group)->docFreq;
      const auto& at = all.emplace_back(word, edge, docFreq);
      starting[(size_t)word->first].push_back(&at);
      ending[(size_t)word->end()].push_back(&at);
    }
    for (InText& at : all) {
      auto take = [&](std::vector<const InText*>& to, int32_t place, const auto& from) {
        if (place == 0 || place == std::ssize(typed.places) || typed.places[(size_t)place - 1].next == Link::BARRIER) return;
        for (const auto* other : from[(size_t)place]) if (other->word->group == at.word->group) to.push_back(other);
      };
      take(at.before, at.word->first, ending);
      take(at.behind, at.word->end(), starting);
    }
    return all;
  }

  // A word does not stand for initials if it is in more than so many times the documents of
  // one that can be split. And a row is looked for by the rarest word that it needs, if that is
  // not in more than so many: "a a" is in too many places, "a a milne" is not.
  static constexpr int64_t INITIALS = 10;
  static constexpr int64_t ROW_LEADS = 25;
  // The rarer neighbor of a word that may be missing is in no more than so many: "the and of" is
  // hardly a name, and the positions of both would be read in a good part of all documents.
  static constexpr int64_t PAIR_LEADS = 80;

  bool rareForInitials(const Word& word, std::function_ref<bool(int64_t)> atMost) const {
    if (atMost(INITIALS * splittable)) return true;
    note("'{}': not read as initials, more than {} documents have it", word.form, INITIALS * splittable);
    return false;
  }

  bool mayBeInitials(const Word& word) const {
    if (word.kind != Kind::TYPED || word.places != 1 || typed.corrections((size_t)word.group).spacingOff) return false;
    size_t letters = TypedWords::casedLetters(word.form).size();
    return letters == 2 || letters == 3;
  }

  // The words of one place as rows of single letters (see Spellings).
  std::span<const Spellings::Initials> initials(std::span<const Word* const> words, std::span<const Spelling> spellings,
                                                std::function_ref<bool(int64_t)> atMost) {
    std::vector<Spellings::Initials> all;
    for (const Word* word : words) {
      if (!mayBeInitials(*word)) continue;
      if (!rareForInitials(*word, atMost)) break;
      const auto letters = TypedWords::casedLetters(copy(word->form));
      if (letters.size() == 2 && std::ranges::any_of(spellings, [&](const Spelling& s) {
            return s.group == word->group && s.kind == Spelling::Kind::SPLIT && !s.begun && s.term == letters[0];
          })) continue;  // that finds the same without a neighbor

      auto guard = scratch.rewindScopeGuard();
      std::vector<Spelling> of;
      for (const auto& letter : letters) of.push_back(lookUp((size_t)word->group, letter, false, false));
      auto rarest = pool.make_span_zeroed<int64_t>(typed.fields.size());
      for (size_t f = 0; f < rarest.size(); f++) {
        rarest[f] = std::ranges::min(of | std::views::transform([&](const auto& letter) { return letter.docFreq[f]; }));
      }
      if (most(rarest) == 0) continue;
      auto docFreq = pool.make_span<int64_t>(rarest.size());
      std::ranges::transform(rarest, docFreq.begin(), [](int64_t docs) { return docs == 0 ? 0 : Spellings::Initials::UNCOUNTED; });
      auto counted = pool.make_span_zeroed<CountedSplit>(rarest.size());
      Spelling row{.term = letters.front(), .second = letters.back(), .group = word->group,
                   .kind = Spelling::Kind::SPLIT, .from = Reading::SPACING, .spacing = 1};
      if (letters.size() == 3) row.inner = pool.copy_span(std::span(letters).subspan(1, 1));
      row.atCaret = word->unfinished && !completionLimited;
      row.docFreq = docFreq;
      all.push_back({row, rarest, docFreq, counted, pool.make_span_zeroed<bool>(rarest.size()), pool.make<const Spellings::Initials::Beside*>(nullptr)});
    }
    return pool.copy_span(std::span(all));
  }

  // Finds the documents of a query in the segments. They do not depend on the text, so the filter
  // cache keeps them.
  struct KeptDocs {
    // To read a phrase, by documents that can have it. Measured on rows.
    static constexpr double NANOS_PER_DOC = 20;

    Query::Context& context;
    std::span<int32_t> upper;
    std::span<CountedSplit::Segment> segments;
    bool all = true;

    KeptDocs(Query::Context& context, std::span<int32_t> upper)
        : context(context), upper(upper),
          segments(arenaCreate<std::unique_ptr<CountedSplit::Segment[]>>(
              context.arena(), std::make_unique<CountedSplit::Segment[]>(upper.size()))->get(), upper.size()) {}

    FilterCache::Use* use(const Query& query) const {
      return context.planningContext().getFilterUse(query, FilterKeyScope::SEGMENT_STABLE, FilterCache::AdmissionLane::EXPANSION);
    }

    void know(size_t ord, DocSet* docs) {
      segments[ord].docs.borrow(docs);
      upper[ord] = docs->card();
    }

    // Where the cache does not have them, they are read if that is to be done `now`, or once
    // requests have paid as many nanoseconds as `price` says. To have them spares this one as many
    // as `spared` says.
    void find(IndexReader::Segment& segment, FilterCache::Use* use, double spared, double price, bool now, auto&& read) {
      const auto ord = (size_t)segment.ord;
      if (PrefixPair::docsForTests == PrefixPair::Docs::WINDOWS) {
        all = false;
        return;
      }
      const auto work = FilterCache::Work::nanoseconds(spared);
      if (auto resident = use ? use->look(ord) : std::nullopt) {
        know(ord, use->accept(std::move(*resident), work).docSet());
        return;
      }
      auto claim = use ? use->probeUnfinished(ord, work, price) : FilterCache::Probe();
      const bool shares = claim.kind() == FilterCache::Probe::Kind::BUILD;
      if (!now && !shares) {
        all = false;
        return;
      }
      const auto begin = std::chrono::steady_clock::now();
      std::shared_ptr<DocSet> made = read();
      const auto nanos = QueryPrep::elapsedBuildNanos(begin);
      if (auto* kept = segments[ord].docs.keep(context.planningContext().memoryTracker, made)) upper[ord] = kept->card();
      else all = false;
      if (shares) use->offerShared(ord, std::move(made), nanos, &claim);
    }
  };

  // Finds the documents of a row in a field. They are read if the neighbors of the row have, one
  // with another, as many of the documents `asked` for as there are with its letters: the search
  // would read more. Otherwise the phrases with the neighbors are read (see besideNeighbor), and
  // the letters for the next requests: from the second one on if few have them (see splitSample),
  // or else once requests have so paid for them. What a row matches is the same. Returns whether
  // all are known.
  bool findRow(const Spellings::Initials& of, size_t f, int64_t asked) {
    const auto field = typed.fields[f].name;
    auto& query = of.row.query(context, field);
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    const auto row = of.row.row();
    boost::container::small_vector<CachedTermInfo*, 3> letters(row.size());
    for (size_t i = 0; i < row.size(); i++) letters[i] = context.getCachedTerminfo(info, row.term(i), TERM_STATS | TERM_DOCS);
    KeptDocs found(context, pool.make_span_zeroed<int32_t>(context.numSegments()));
    auto* use = found.use(query);
    Query::Weight* weight = nullptr;
    const bool few = of.rarest[f] <= typed.rules.splitSample;
    const double share = std::min(1.0, (double)asked / (double)of.rarest[f]);
    for (auto& segment : context.topReader.segments()) {
      const auto ord = (size_t)segment.ord;
      int32_t lead = segment.maxDoc();
      for (const auto* letter : letters) lead = std::min(lead, letter ? letter->docFreq(segment.ord) : 0);
      found.upper[ord] = lead;
      if (lead == 0) continue;
      if (auto* before = of.counted[f].docs(segment.ord)) {
        found.know(ord, before);
        continue;
      }
      const double price = lead * KeptDocs::NANOS_PER_DOC;
      found.find(segment, use, price * share, few ? 0 : price, share == 1, [&] {
        if (!weight) weight = query.createWeight(context, 0);
        return QueryPrep::materializeRawFilter(*weight, nullptr, segment);
      });
    }
    of.counted[f] = {found.upper, found.segments};
    return found.all;
  }

  // The live documents of a row that are known.
  int64_t liveDocs(const CountedSplit& counted) const {
    int64_t docs = 0;
    for (auto& segment : context.topReader.segments()) {
      auto* known = counted.docs(segment.ord);
      if (!known) continue;
      auto* live = segment.liveDocSet();
      docs += live ? DocSet::intersectionCard(known, live) : known->card();
    }
    return docs;
  }

  // Counts a row in a field, once for all steps, but for what a later one asks besides. For the
  // price the first sample is enough, whether more is known or not. A row that it has not seen is
  // taken to be in as many documents as could be missed so. One that is nowhere is left out: it
  // would raise the highest score of each document with its letters.
  void countRow(const Spellings::Initials& of, size_t f, int64_t asked) {
    auto& docFreq = of.docFreq[f];
    if (docFreq == 0 || asked == 0 || of.found[f]) return;
    of.found[f] = findRow(of, f, asked);
    const int64_t live = of.found[f] ? liveDocs(of.counted[f]) : -1;
    const int64_t first = splitParts() * PairCount::BLOCK;
    if (live == 0) docFreq = 0;
    if (docFreq != Spellings::Initials::UNCOUNTED) return;
    if (live > 0 && of.rarest[f] <= first) {
      docFreq = live;
      return;
    }
    const auto field = typed.fields[f].name;
    auto* use = hasDeletes ? nullptr : context.planningContext().getFilterUse(of.row.query(context, field),
        FilterKeyScope::SEGMENT_STABLE, FilterCache::AdmissionLane::EXPANSION);
    if (auto* known = use ? static_cast<const FrequencyEstimate*>(use->loadFact()) : nullptr) {
      docFreq = known->docFreq;
      return;
    }
    auto guard = scratch.rewindScopeGuard();
    PairCount count(scratch, of.rarest[f], splitParts(), false);
    count.readSample(context, of.row, field, splitParts(), nullptr);
    docFreq = count.most() == 0 ? 0 : std::max({int64_t{1}, count.estimate(), of.rarest[f] / first});
    if (use && use->takesFact()) use->storeFact(std::make_shared<FrequencyEstimate>(docFreq));
  }

  // The documents where a row stands beside its neighbor. Where those of the row are known, only the
  // ones that have the neighbor, too, are checked: a phrase looks for the next document that has all
  // of its words, however far that is. Otherwise the phrase is read, led by the rarer neighbor.
  CountedSplit besideNeighbor(const Spellings::Initials& of, const Spelling& s, size_t f) {
    for (auto* known = *of.beside; known; known = known->next) {
      if (known->field == f && known->neighbor == s.beside) return known->counted;
    }
    const CountedSplit& row = of.counted[f];
    auto guard = scratch.rewindScopeGuard();
    const auto field = typed.fields[f].name;
    CachedFieldInfo& info = *context.getCachedFieldInfo(field);
    std::vector<CachedTermInfo*> forms;
    for (auto form : s.beside.before.empty() ? s.beside.behind : s.beside.before) {
      if (auto* term = context.getCachedTerminfo(info, form, TERM_STATS | TERM_DOCS)) forms.push_back(term);
    }
    KeptDocs found(context, pool.copy_span(row.upper));
    auto candidates = [&](int32_t ord) {
      int64_t docs = 0;
      for (auto* form : forms) docs += form->docFreq(ord);
      return std::min<int64_t>(docs, row.upper[(size_t)ord]);
    };
    int64_t most = 0;
    for (auto& segment : context.topReader.segments()) most += candidates(segment.ord);
    auto& query = s.query(context, field);
    // A few are found faster than they are looked up.
    auto* use = most > splitParts() * PairCount::BLOCK ? found.use(query) : nullptr;
    PhraseQuery::Weight* phrase = nullptr;
    std::vector<int32_t> both;
    for (auto& segment : context.topReader.segments()) {
      if (row.upper[(size_t)segment.ord] == 0) {
        if (auto* none = row.docs(segment.ord)) found.know((size_t)segment.ord, none);
        continue;
      }
      pollReadRequest();
      const double price = (double)candidates(segment.ord) * KeptDocs::NANOS_PER_DOC;
      found.find(segment, use, price, 0, true, [&]() -> std::unique_ptr<DocSet> {
        if (!phrase) phrase = query.createPositionalWeight(context, 0);
        auto* known = row.docs(segment.ord);
        if (!known) return QueryPrep::materializeRawFilter(*phrase, nullptr, segment);
        both.clear();
        for (auto* form : forms) {
          if (form->docFreq(segment.ord) == 0) continue;
          QueryPrep::DocSetScorer rows(known, segment.maxDoc());
          DocsOnlyEnum list(*form->docsState((size_t)segment.ord));
          int32_t at = list.nextDoc();
          for (int32_t doc = rows.next(); doc != PostingsReader::END;) {
            if (at < doc) at = list.advance(doc);
            if (at == doc) both.push_back(doc);
            doc = at == doc ? rows.next() : at == PostingsReader::END ? at : rows.advance(at);
          }
        }
        std::ranges::sort(both);
        both.erase(std::ranges::unique(both).begin(), both.end());
        DocSetBuilder beside(segment.maxDoc());
        if (!both.empty()) {
          if (auto* pairs = phrase->createWordScorer(scratch, segment)) {
            for (int32_t doc : both) {
              int32_t at = pairs->approximationDocId();
              if (at < doc) at = pairs->approximationAdvance(doc);
              if (at == doc && pairs->matches()) beside.add(doc);
            }
          }
        }
        return beside.build();
      });
    }
    auto* counted = pool.make<CountedSplit>(CountedSplit{found.upper, found.segments});
    if (found.all) *of.beside = pool.make<const Spellings::Initials::Beside>(s.beside, f, *counted, *of.beside);
    return *counted;
  }

  // Words that can stand beside a place, and the documents that have them, added up by field.
  struct Forms {
    std::vector<std::string_view> terms;
    std::vector<int64_t> docs;

    explicit Forms(size_t fields) : docs(fields) {}

    void add(std::string_view term, std::span<const int64_t> docFreq) {
      if (most(docFreq) == 0) return;
      terms.push_back(term);
      for (size_t f = 0; f < docFreq.size(); f++) docs[f] += docFreq[f];
    }
  };

  // Calls with every whole word that can stand for a neighbor, and the first reading that allows it.
  template<class Visit>
  void eachForm(const InText& neighbor, std::span<const Edge> edges, Visit&& visit) {
    for (const Spelling& s : edges[neighbor.edge].spellings) {
      if (s.group != neighbor.word->group) continue;
      using enum Spelling::Kind;
      if (s.kind == COMPLETION) {
        if (s.edits == 0) visit(s.from, copy(neighbor.word->form), neighbor.docFreq);
      } else if (s.kind == TYPED || s.kind == MARK || s.kind == CORRECTION) {
        visit(s.from, s.term, s.docFreq);
      }
    }
  }

  // Behind all else that the place of a word can be, its neighbors without it (see Spellings).
  // What costs nothing is not counted: that they are somewhere is enough.
  void addNeighbors(const InText& at, std::span<const Edge> edges, Edge& edge) {
    std::vector<Spelling> found;
    const Spelling neighbors{.term = {}, .group = at.word->group, .kind = Spelling::Kind::NEIGHBORS, .spacing = 1};
    auto formsOf = [&](std::span<const InText* const> words, Reading reading) {
      Forms forms(typed.fields.size());
      for (const InText* word : words) {
        eachForm(*word, edges, [&](Reading from, std::string_view form, std::span<const int64_t> docFreq) {
          if (from <= reading) forms.add(form, docFreq);
        });
      }
      return forms;
    };
    // Zero for two that are too frequent in a field.
    auto rarer = [&](size_t f, int64_t before, int64_t behind, Reading reading) {
      const int64_t docs = std::min(before, behind), limit = PAIR_LEADS * splittable;
      if (docs <= limit) return docs;
      note("'{}': not optional between '{}' and '{}'{} in '{}', more than {} documents have each of them", at.word->form,
           at.before.front()->word->form, at.behind.front()->word->form,
           reading == Reading::CORRECTED ? " with corrections" : "", typed.fields[f].name, limit);
      return int64_t{0};
    };
    size_t known = 0;
    for (Reading reading : READINGS) {
      if (reading > allowed) break;
      Forms before = formsOf(at.before, reading), behind = formsOf(at.behind, reading);
      const size_t count = before.terms.size() + behind.terms.size();
      if (before.terms.empty() || behind.terms.empty() || count == known) continue;
      known = count;
      auto docFreq = pool.make_span<int64_t>(typed.fields.size());
      for (size_t f = 0; f < docFreq.size(); f++) docFreq[f] = rarer(f, before.docs[f], behind.docs[f], reading);
      Spelling s = neighbors;
      s.from = reading;
      s.docFreq = docFreq;
      s.count = most(docFreq);
      s.beside = {pool.copy_span(std::span<const std::string_view>(before.terms)),
                  pool.copy_span(std::span<const std::string_view>(behind.terms))};
      if (s.count > 0) found.push_back(s);
    }
    for (const InText* behind : at.behind) {
      if (fuzzy_units::count(behind->word->form) < 2) continue;
      for (const Spelling& beginning : edges[behind->edge].spellings) {
        if (beginning.group != at.word->group || beginning.kind != Spelling::Kind::COMPLETION || beginning.edits > 0) continue;
        for (const InText* before : at.before) {
          Spelling s = neighbors;
          s.term = before->word->form;
          s.second = beginning.term;
          s.begun = true;
          auto docFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
          auto counted = pool.make_span_zeroed<CountedSplit>(typed.fields.size());
          for (size_t f = 0; f < docFreq.size(); f++) {
            if (rarer(f, before->docFreq[f], beginning.docFreq[f], Reading::TYPED) == 0) continue;
            auto guard = scratch.rewindScopeGuard();
            auto prefix = beginning.prefixes[f]->declareFrequency(context);
            PairCount count(scratch, before->docFreq[f], 1, false);
            count.open(context, s, typed.fields[f].name, prefix);
            counted[f] = count.counted(context, &prefix);
            docFreq[f] = std::ranges::max(counted[f].upper);
          }
          s.docFreq = docFreq;
          s.counted = counted;
          s.count = most(docFreq);
          if (s.count > 0) found.push_back(s);
        }
      }
    }
    if (found.empty()) return;
    std::vector<Spelling> spellings(std::from_range, edge.spellings);
    const auto last = std::ranges::find_last(spellings, at.word->group, &Spelling::group).begin();
    spellings.insert(last + 1, found.begin(), found.end());
    edge.spellings = pool.copy_span(std::span(spellings));
  }

  // Puts the rows of a place behind the marks of their group, beside what `edges` has for the
  // neighbors. To look for the beginning of the next word behind a row, every word that begins
  // so would be read, so until that is finished the row can stand anywhere.
  void addRows(std::span<const InText> words, std::span<const Edge> edges, Edge& edge) {
    const bool lone = typed.places.size() == 1;
    const int64_t limit = ROW_LEADS * splittable;
    for (const auto& initials : edge.initials) {
      const auto& row = initials.row;
      const auto& rarest = initials.rarest;
      const InText& at = *std::ranges::find_if(words, [&](const InText& at) { return at.word->group == row.group; });
      const bool open = lone || std::ranges::any_of(at.behind, [](const InText* next) { return next->word->unfinished; });
      const auto last = std::ranges::find_last(edge.spellings, row.group, &Spelling::group).begin();
      const auto& written = *std::ranges::find(edge.spellings, row.group, &Spelling::group);
      std::vector<Spelling> spellings(edge.spellings.begin(), last + 1);
      auto anywhere = [&](size_t f) { return open && rarest[f] <= limit; };
      // A neighbor by its forms of one reading.
      struct Beside {
        const InText& neighbor;
        bool before;
        Reading from;
        Forms forms;
      };
      std::vector<Beside> besides;
      auto findForms = [&](const InText& neighbor, bool before) {
        for (Reading from : {Reading::SPACING, Reading::CORRECTED}) {
          Beside beside{neighbor, before, from, Forms(rarest.size())};
          eachForm(neighbor, edges, [&](Reading allowed, std::string_view form, std::span<const int64_t> docFreq) {
            if (std::max(allowed, Reading::SPACING) == from) beside.forms.add(form, docFreq);
          });
          if (!beside.forms.terms.empty()) besides.push_back(std::move(beside));
        }
      };
      for (const InText* neighbor : at.before) findForms(*neighbor, true);
      for (const InText* neighbor : at.behind) findForms(*neighbor, false);
      for (size_t f = 0; f < rarest.size(); f++) {
        int64_t asked = anywhere(f) ? rarest[f] : 0;
        for (const Beside& beside : besides) {
          int64_t docs = std::min(rarest[f], beside.forms.docs[f]);
          if (!anywhere(f) && docs <= limit) asked += docs;
        }
        countRow(initials, f, asked);
      }
      auto add = [&](Spelling s, auto&& frequency) {
        // A later step may find more, so this one has its own copy.
        auto counted = pool.copy_span(initials.counted);
        auto docFreq = pool.make_span_zeroed<int64_t>(row.docFreq.size());
        for (size_t f = 0; f < docFreq.size(); f++) {
          if (row.docFreq[f] == 0 || (docFreq[f] = frequency(f)) == 0 || !s.beside.any()) continue;
          counted[f] = besideNeighbor(initials, s, f);
          if (std::ranges::max(counted[f].upper) == 0) docFreq[f] = 0;
        }
        s.counted = counted;
        s.docFreq = docFreq;
        s.count = most(docFreq);
        if (s.count > 0) spellings.push_back(s);
      };
      if (open) add(row, [&](size_t f) -> int64_t {
        if (anywhere(f)) return lone ? std::max(row.docFreq[f], written.docFreq[f]) : row.docFreq[f];
        note("'{}': not read as initials anywhere in '{}', more than {} documents have each letter",
             at.word->form, typed.fields[f].name, limit);
        return 0;
      });
      for (const Beside& beside : besides) {
        Spelling s = row;
        s.from = beside.from;
        (beside.before ? s.beside.before : s.beside.behind) = pool.copy_span(std::span<const std::string_view>(beside.forms.terms));
        add(s, [&](size_t f) -> int64_t {
          if (beside.forms.docs[f] == 0 || anywhere(f)) return 0;
          if (std::min(rarest[f], beside.forms.docs[f]) <= limit) return row.docFreq[f];
          note("'{}': not read as initials beside '{}' in '{}', more than {} documents have each of them",
               at.word->form, beside.neighbor.word->form, typed.fields[f].name, limit);
          return 0;
        });
      }
      spellings.append_range(std::ranges::subrange(last + 1, edge.spellings.end()));
      edge.spellings = pool.copy_span(std::span(spellings));
    }
  }

public:
  Chooser(Query::Context& context, const TypedWords& typed, SpellingChoice* choice)
      : context(context), typed(typed), choice(choice), pool(context.pool),
        allowed(typed.rules.loosest),
        splittable(std::max(typed.rules.splitCount, context.topReader.liveDocs() / typed.rules.splitShare)),
        begunSplittable(std::max(typed.rules.begunSplitCount, context.topReader.liveDocs() / typed.rules.begunSplitShare)),
        commonSplitThreshold(std::max(typed.rules.splitCount, context.topReader.liveDocs() / typed.rules.commonSplitShare)),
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
      group.staged |= info->staged();
      bool words = type == FieldType::TEXT;
      if (words) group.mostDocuments = std::max(group.mostDocuments, info->fieldStats.docsWithField);
      for (auto& segment : context.topReader.segments()) {
        const DecodedFieldRecord* record = info->segInfos.at(segment);
        if (record == nullptr) continue;
        group.dictionaries.push_back({f, segment, *record, readers.make<TermsEnum>(readers, segment.postingsReader(), *record), words, hasDeletes ? segment.numDeletes() : 0});
      }
    }
  }

  Edge edge(std::span<const Word* const> words, std::span<const Spelling> literal,
            std::span<std::array<Spellings::Presence, 2>> present, const Edge* earlier, bool protectedSource) {
    auto guard = scratch.rewindScopeGuard();
    const Word& first = *words.front();
    Edge edge{.first = first.first, .places = first.places};
    if (first.strict) {
      if (earlier) return *earlier;
      std::vector<Spelling> exact;
      exact.reserve(words.size());
      for (size_t i = 0; i < words.size(); ++i) {
        const auto& word = *words[i];
        assert(word.strict);
        bool completes = word.unfinished && !completionLimited;
        auto spelling = completes ? beginnings.at({word.group, word.form}).spelling : literal[i];
        spelling.atCaret = completes;
        add(exact, spelling);
      }
      edge.spellings = pool.copy_span(std::span(exact));
      return edge;
    }
    const bool point = overPoint(first);
    auto counts = present.subspan((size_t)edge.first, (size_t)edge.places);
    auto fits = [&](int64_t threshold) {
      return std::ranges::all_of(counts, [&](auto& count) { return atMost(count[point], threshold); });
    };
    auto upperBound = [&] {
      return std::ranges::max(counts | std::views::transform([&](const auto& count) { return count[point].upper; }));
    };
    const int64_t lower = std::ranges::max(counts | std::views::transform([&](const auto& count) {
      return count[point].stated.lower;
    }));
    bool absent = fits(0);
    bool free = absent && typed.rules.replaceMissing && !protectedSource;
    if (earlier && free) return *earlier;
    Reading spaced = free ? Reading::TYPED : Reading::SPACING;
    Reading corrected = free ? Reading::TYPED : Reading::CORRECTED;

    std::vector<Repairs> searches;
    searches.reserve(words.size());
    bool complete = true;
    for (const Word* word : words) {
      bool correctPrefix = word->unfinished && !completionLimited && typed.rules.correctBeginnings
          && (allowed == Reading::CORRECTED || free);
      auto& repairs = searches.emplace_back(search(*word, false, corrected <= allowed, fits),
          search(*word, true, correctPrefix, fits), SimilarTerms(scratch, typed.fields.size(), hasDeletes));
      auto group = (size_t)word->group;
      complete = complete && run(repairs, group);
    }
    if (!complete) {
      for (auto& repairs : searches) {
        repairs.whole = repairs.beginning = {};
        repairs.found.clear();
      }
      warnScanLimit(first.form);
    }

    auto correctionDocFreq = pool.make_span_zeroed<int64_t>(typed.fields.size());
    if (earlier) std::ranges::copy(earlier->correctionDocFreq, correctionDocFreq.begin());
    else if (!free) for (size_t i = 0; i < words.size(); ++i) {
      if (words[i]->kind != Kind::TYPED) continue;
      for (size_t f = 0; f < correctionDocFreq.size(); ++f) {
        correctionDocFreq[f] = std::max(correctionDocFreq[f], literal[i].docFreq[f]);
      }
    }

    auto kept = earlier ? earlier->spellings : std::span<const Spelling>();
    std::vector<Spelling> spellings;
    Splits splits;
    auto canSplit = [&](const Word& word) {
      return word.kind == Kind::TYPED && whole(word) && spaced <= allowed && word.form.size() > 1
          && !typed.corrections((size_t)word.group).spacingOff;
    };
    const bool allowBegun = !completionLimited && (absent ? !earlier : allowed == Reading::CORRECTED);
    std::vector<std::pair<size_t, std::span<const SimilarTerm>>> replacements;
    for (size_t i = 0; i < words.size(); ++i) {
      const Word& word = *words[i];
      size_t group = (size_t)word.group;
      bool completes = word.unfinished && !completionLimited;
      auto& repairs = searches[i];
      std::vector<std::string> forms;
      if (word.kind == Kind::JOIN) {
        forms = markedJoins(word);
      } else if (word.kind == Kind::TYPED && (spaced <= allowed || repairs.whole.reach || repairs.beginning.reach)) {
        auto pointed = pointedForm(word.form);
        if (!pointed.empty() && !rareForInitials(word, fits)) pointed.clear();
        forms = markedForms(word.form, std::move(pointed));
      }
      size_t writtenAt = spellings.size();
      Reading writtenReading = closesSpace(word) ? Reading::SPACING : Reading::TYPED;
      std::span<const Spelling> marks;
      if (earlier) {
        auto known = spellingsOfWord(kept);
        auto next = std::ranges::find(known, Spelling::Kind::MARK, &Spelling::kind);
        spellings.insert(spellings.end(), known.begin(), next);
        marks = {next, known.end()};
      } else {
        Spelling written = completes ? beginnings.at({word.group, word.form}).spelling : literal[i];
        written.from = writtenReading;
        written.spacing = word.kind == Kind::JOIN;
        if (completes && std::ranges::any_of(typed.fields, [&](const auto& field) {
              return field.group == word.group && field.adaptivePrefixLength;
            })) {
          // The literal comes from indexed counts, like the estimate for the prefix.
          written.wholeDocFreq = pool.copy_span(literal[i].docFreq);
        }
        add(spellings, written);
      }
      bool begun = allowBegun && word.unfinished;
      if ((!earlier || begun) && canSplit(word)) {
        if (!earlier) collectSplits(splits, word, spellings.size(), lower, !absent, spaced, fits, words.size() > 1, false);
        if (begun) collectSplits(splits, word, spellings.size(), lower, !absent, spaced, fits, words.size() > 1, true);
      }
      if (earlier) spellings.append_range(marks);
      else if (!typed.corrections(group).spacingOff) {
        // While nothing else is typed, th is likely the beginning of a word. A rare t.h
        // would come before all of them.
        bool lone = completes && typed.places.size() == 1;
        addMarks(repairs, word, forms, word.kind == Kind::JOIN ? writtenReading : spaced,
                 lone ? spellings[writtenAt].docFreq : std::span<const int64_t>{}, spellings);
      }

      screen(repairs, word, forms, fits, upperBound);
      auto cut = cutCorrections(repairs.found.all());
      if (std::ranges::any_of(cut.beginnings, [](const SimilarTerm& term) { return term.edits != SimilarTerm::NO_EDITS; })
          && !roomForUnion(group, cut.beginnings)) {
        // Reserve the available expansion work for terms that need it to match at all.
        warnLimit(std::format("'{}': corrected beginnings were limited by the expansion budget", word.form));
        cut = cutCorrections(repairs.found.all(), true);
      }
      edge.candidates += (int64_t)cut.candidates;
      if (cut.candidates > Spellings::MAX_CORRECTIONS) {
        note("'{}': kept {} of {} spelling corrections", word.form, Spellings::MAX_CORRECTIONS, cut.candidates);
      }

      size_t admitted = addCorrectedBeginning(spellings[writtenAt], cut.beginnings, corrected, spellings) ? cut.beginnings.size() : 0;
      for (auto& term : cut.terms.first(admitted)) term.edits = term.beginningEdits;
      for (const auto& term : cut.terms.subspan(admitted)) {
        if (term.edits == SimilarTerm::NO_EDITS) continue;
        Spelling s = spell(group, term);
        s.kind = Spelling::Kind::CORRECTION;
        s.from = corrected;
        s.edits = term.edits;
        add(spellings, s);
      }
      if (completes) for (auto& s : std::span(spellings).subspan(writtenAt)) s.atCaret = true;
      if (free && !cut.terms.empty()) replacements.emplace_back(group, cut.terms);
    }
    auto beatsCorrections = [&](int64_t count) {
      return count != 0 && std::ranges::none_of(replacements, [&](const auto& entry) {
        auto [group, terms] = entry;
        return std::ranges::any_of(terms, [&](const SimilarTerm& term) {
          return term.edits == 1 && term.count() >= count
              && (term.leastLive() >= count || liveFrequency(group, term.term, false, count) >= count);
        });
      });
    };
    int baseline = SimilarPattern::MAX_EDITS;
    for (const auto& s : spellings) {
      if (!Edge::sharesCorrectionPrice(s)) continue;
      baseline = std::min(baseline, s.edits);
      for (size_t f = 0; f < correctionDocFreq.size(); ++f) {
        correctionDocFreq[f] = std::max(correctionDocFreq[f], s.docFreq[f]);
      }
    }
    if (!splits.pairs.empty()) {
      if (chooseSplits(splits, lower, fits, beatsCorrections)) baseline = 0;
      for (const auto& site : splits.sites | std::views::reverse) {
        if (site.chosen) spellings.insert(spellings.begin() + (ptrdiff_t)site.at, *site.chosen);
      }
    }
    for (auto& s : spellings) {
      if (Edge::sharesCorrectionPrice(s)) {
        for (int e = baseline; e < s.edits; ++e) s.discount *= FURTHER_EDIT;
      } else if (free && s.kind == Spelling::Kind::SPLIT && s.from == Reading::SPACING
                 && !joinsThousands(s.term, s.second)) {
        auto frequency = pool.make_span<int64_t>(s.docFreq.size());
        for (size_t f = 0; f < frequency.size(); f++) {
          frequency[f] = s.in(f) == Spelling::Presence::ABSENT ? 0 : std::max(s.docFreq[f], correctionDocFreq[f]);
        }
        s.docFreq = frequency;
      }
    }
    edge.correctionDocFreq = correctionDocFreq;
    edge.spellings = pool.copy_span(std::span(spellings));
    return edge;
  }

  // What the query cache has, or could take, for the words of an edge.
  struct Kept {
    FilterCache::Use* use = nullptr;
    const ChosenWord* chosen = nullptr;
  };

  // Only for finished words in one place, for which nothing depends on the text around. Not where
  // the request has an allowance, or where it is to be explained.
  Kept recall(std::span<const Word* const> words, bool further) {
    const Word& one = *words.front();
    if (one.places != 1 || examined.limit != nullptr || context.planningContext().proofNotes) return {};
    if (std::ranges::any_of(words, [](const Word* word) { return word->unfinished || word->kind == Kind::JOIN; })) return {};
    if (keyOfRules.isEmpty()) {
      keyOfRules.appendTag(FilterKeyTag::CHOSEN_WORD);
      const auto& rules = typed.rules;
      keyOfRules.appendByte((uint8_t)rules.loosest);
      keyOfRules.appendBool(rules.replaceMissing);
      for (int64_t n : {rules.common, rules.splitCount, rules.splitShare,
                       rules.commonSplitShare, rules.commonSplitRatio, rules.commonSplitLetters, rules.splitSample}) keyOfRules.appendInt64(n);
      keyOfRules.appendSize(typed.fields.size());
      for (const auto& field : typed.fields) {
        keyOfRules.appendString(field.name);
        keyOfRules.appendInt32(field.group);
      }
      for (size_t group = 0; group < groups.size(); group++) {
        const auto& policy = typed.corrections(group);
        keyOfRules.appendBool(policy.lengths.has_value());
        if (policy.lengths) {
          keyOfRules.appendInt32(policy.lengths->first);
          keyOfRules.appendInt32(policy.lengths->second);
        }
        keyOfRules.appendByte((uint8_t)policy.noEdits);
        keyOfRules.appendBool(policy.off);
        keyOfRules.appendBool(policy.spacingOff);
      }
      for (const Word& word : typed.words) {
        if (word.places == 1 || word.kind == Kind::JOIN || overPoint(word)) continue;
        for (int32_t p = word.first; p < word.end(); p++) longer.emplace_back(p, &word);
      }
      std::ranges::stable_sort(longer, {}, &std::pair<int32_t, const Word*>::first);
    }
    FilterKeyBuilder key = keyOfRules;
    key.appendBool(further);
    auto append = [&](const Word& word) {
      key.appendInt32(word.group);
      key.appendByte((uint8_t)word.kind);
      key.appendByte((word.noEdit ? 1 : 0) | (word.strict ? 2 : 0));
      key.appendString(word.form);
    };
    key.appendSize(words.size());
    for (const Word* word : words) append(*word);
    // Another group can have a longer word there, which says how frequent that is as well.
    for (auto [place, other] : std::ranges::equal_range(longer, one.first, {}, &std::pair<int32_t, const Word*>::first)) {
      if (other->unfinished) return {};
      append(*other);
    }
    auto* use = context.planningContext().getFactUse(std::move(key), FilterCache::AdmissionLane::EXPANSION);
    return {use, use ? static_cast<const ChosenWord*>(use->loadFact()) : nullptr};
  }

  const Spellings& all(const Spellings* earlier) {
    if (earlier) completionLimited = earlier->completionLimited;
    if (!earlier) {
      if (auto first = std::ranges::find(typed.words, true, &Word::unfinished); first != typed.words.end()) {
        admitBeginnings(std::span(first, typed.words.end()));
      }
    }
    std::vector<const Word*> words;
    for (const Word& word : typed.words) {
      if (!closesSpace(word) || allowed != Reading::TYPED) words.push_back(&word);
    }
    std::ranges::stable_sort(words, {}, [&](const Word* word) { return std::pair(placesOf(word), word->group); });
    auto byEdge = words | std::views::chunk_by([&](auto* a, auto* b) { return placesOf(a) == placesOf(b); });

    auto offers = earlier ? earlier->synonyms : typed.synonyms ? findSynonyms() : std::span<const Spellings::SynonymOffer>{};
    std::set<std::pair<int32_t, int32_t>> protectedSources;
    for (const auto& offer : offers) {
      // A term offer has a live witness. For a phrase, only a live hit in
      // the sample gives it a positive count; unsampled matches can still score.
      if (offer.spelling.count > 0 && offer.spelling.synonymSource.size() == 1) {
        protectedSources.emplace(offer.first, offer.end);
      }
    }
    auto protectedSource = [&](int32_t first, int32_t end) {
      return !protectedSources.empty() && protectedSources.contains({first, end});
    };

    auto present = earlier ? earlier->present : pool.make_span_zeroed<std::array<Spellings::Presence, 2>>(typed.places.size());
    std::vector<Spelling> literal;
    std::vector<Kept> kept;
    std::vector<Spellings::TermPresence*> found(words.size());  // for the query cache, or if there are deletes
    if (!earlier) {
      literal.reserve(words.size());
      std::vector<std::array<std::vector<MultiTermQuery*>, 2>> prefixes(frequencies.empty() ? 0 : present.size());
      std::vector<std::array<std::vector<Spellings::TermPresence*>, 2>> terms(hasDeletes ? present.size() : 0);
      for (auto same : byEdge) {
        const auto& one = *same.front();
        const auto& known = kept.emplace_back(protectedSource(one.first, one.end()) ? Kept{} : recall(std::span(same), false));
        for (size_t i = 0; i < same.size(); i++) {
          const Word* word = same[i];
          bool completes = word->unfinished && !completionLimited;
          bool join = word->kind == Kind::JOIN;
          Spellings::TermPresence bounds;
          bounds.word = word;
          if (known.chosen) {
            (Spellings::Known&)bounds = known.chosen->ofWords()[i];
            literal.emplace_back();
          } else {
            literal.push_back(lookUp((size_t)word->group, word->form, word->kind == Kind::VALUE,
                                     join && !completes, hasDeletes && !completes && !join ? &bounds : nullptr));
            if (!hasDeletes) bounds.lower = bounds.upper = literal.back().count;
            bounds.stated = bounds;
          }
          if (join) continue;
          bool uncertain = bounds.lower != bounds.upper;
          auto* made = uncertain || known.use ? pool.make<Spellings::TermPresence>(bounds) : nullptr;
          found[literal.size() - 1] = made;
          const bool point = overPoint(*word);
          for (int32_t p = word->first; p < word->end(); p++) {
            auto& count = present[(size_t)p][point];
            auto widen = [](Spellings::Bounds& all, const Spellings::Bounds& one) {
              all = {std::max(all.lower, one.lower), std::max(all.upper, one.upper)};
            };
            if (completes) {
              const auto& beginning = beginnings.at({word->group, word->form});
              for (const auto& prefix : std::span(frequencies).subspan(beginning.first, beginning.past - beginning.first)) {
                auto [lower, upper] = prefix.liveBounds(hasDeletes);
                widen(count, {lower, upper});
                widen(count.stated, {lower, upper});
                prefixes[(size_t)p][point].push_back(prefix.source());
              }
            } else {
              widen(count, bounds);
              widen(count.stated, bounds.stated);
              if (uncertain) terms[(size_t)p][point].push_back(made);
            }
          }
        }
      }
      for (size_t p = 0; p < prefixes.size(); p++) for (size_t reading : {0u, 1u}) {
        present[p][reading].beginnings = pool.copy_span(std::span(prefixes[p][reading]));
      }
      for (size_t p = 0; p < terms.size(); p++) for (size_t reading : {0u, 1u}) {
        present[p][reading].terms = pool.copy_span(std::span(terms[p][reading]));
      }
    }

    // A repeated word uses the same dictionary work and allowance.
    std::map<std::tuple<std::vector<Word>, std::vector<Link>, int64_t, int64_t, int32_t, bool>, size_t> chosen;
    std::vector<Edge> edges;
    size_t at = 0;
    for (auto same : byEdge) {
      const Word& one = *same.front();
      bool protectedHere = protectedSource(one.first, one.end());
      int64_t count = 0;
      Spellings::Bounds stated;
      int32_t withBeginning = -1;
      for (int32_t p = one.first; p < one.end(); p++) {
        const auto& presence = present[(size_t)p][overPoint(one)];
        count = std::max(count, presence.upper);
        stated.lower = std::max(stated.lower, presence.stated.lower);
        stated.upper = std::max(stated.upper, presence.stated.upper);
        if (!presence.beginnings.empty()) withBeginning = one.first;
      }
      std::vector<Word> anywhere;
      for (auto* word : same) {
        anywhere.push_back(*word);
        anywhere.back().first = 0;
      }
      auto [repeated, fresh] = chosen.try_emplace(
          {std::move(anywhere), std::ranges::to<std::vector>(links(one)), stated.lower, stated.upper, withBeginning, protectedHere}, edges.size());
      const Edge* before = earlier ? &earlier->ofWords[edges.size()] : nullptr;
      if (fresh) {
        // A word that is nowhere has all its corrections in the first step.
        const bool settled = count == 0 && typed.rules.replaceMissing;
        const auto known = !earlier ? kept[edges.size()] : settled || protectedHere ? Kept{} : recall(std::span(same), true);
        if (known.chosen) edges.push_back(known.chosen->open(context, before));
        else {
          edges.push_back(edge(std::span(same), earlier ? std::span<const Spelling>{}
              : std::span<const Spelling>(literal).subspan(at, same.size()), present, before, protectedHere));
          if (known.use && known.use->takesFact()) {
            std::vector<Spellings::Known> bounds;
            if (!earlier) for (auto* word : std::span(found).subspan(at, same.size())) bounds.push_back(*word);
            known.use->storeFact(std::make_shared<ChosenWord>(edges.back(), bounds));
          }
        }
        if (earlier) edges.back().initials = before->initials;
        else if (allowed != Reading::TYPED && !one.strict) {
          edges.back().initials = initials(std::span(same), edges.back().spellings, [&](int64_t threshold) {
            return atMost(present[(size_t)one.first][overPoint(one)], threshold);
          });
        }
      } else {
        const auto reused = edges[repeated->second];
        if (hasDeletes && one.places == 1 && withBeginning < 0 && same.size() == groups.size()) {
          // All groups read this place as the same word in both occurrences.
          present[(size_t)one.first][0] = present[(size_t)reused.first][0];
        }
        edges.push_back(reused);
      }
      edges.back().first = one.first;
      at += same.size();
    }
    // The rest depends on the words around, so it is found anew for every place and in every step.
    auto ofWords = pool.copy_span(std::span(edges));
    const bool between = std::ranges::any_of(typed.places, [](const auto& place) { return place.between; });
    if (typed.rules.likelyFree || between || std::ranges::any_of(edges, [](const Edge& edge) { return !edge.initials.empty(); })) {
      const auto texts = inText(words, edges);
      auto byPlace = texts | std::views::chunk_by([](const auto& a, const auto& b) { return a.edge == b.edge; });
      // A row beside a correction costs no more than that does.
      if (typed.rules.likelyFree) for (auto here : byPlace) {
        auto& edge = edges[here.front().edge];
        if (!protectedSource(edge.first, edge.end())) freeLikely(here, edge);
      }
      for (auto here : byPlace) addRows(here, edges, edges[here.front().edge]);
      for (const InText& at : texts) {
        if (at.word->places == 1 && typed.places[(size_t)at.word->first].between) addNeighbors(at, edges, edges[at.edge]);
      }
    }
    if (!offers.empty()) mergeSynonyms(edges, offers);
    if (SkipStats::enabled) SkipStats::typoTermsExamined += examined.total;
    return *pool.make<Spellings>(Spellings{.edges = pool.copy_span(std::span(edges)), .ofWords = ofWords, .present = present,
                                           .completionLimited = completionLimited, .synonyms = offers});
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

std::vector<std::string_view> TypedWords::casedLetters(std::string_view word) {
  std::vector<std::string_view> letters;
  for (size_t i = 0; i < word.size(); i += letters.back().size()) {
    letters.push_back(word.substr(i, (size_t)std::max(fuzzy_units::sequenceAt(word, i), 1)));
    uint32_t unit;
    fuzzy_units::decode(letters.back(), &unit);
    if (unit & fuzzy_units::INVALID_UNIT) return {};
    una::codepoint::prop p((char32_t)unit);
    if (!p.General_Category_Ll() && !p.General_Category_Lu()) return {};
  }
  return letters;
}

Spelling::Slots Spelling::slots(MemPool& pool) const {
  const auto row = this->row();
  size_t count = phraseTerms() ? row.size() : 0;
  bool before = !beside.before.empty(), behind = !beside.behind.empty();
  auto words = pool.make_span<std::span<const std::string_view>>(count + before + behind);
  if (before) words.front() = beside.before;
  auto terms = pool.make_span<std::string_view>(count);
  for (size_t i = 0; i < count; ++i) {
    terms[i] = row.term(i);
    words[i + before] = terms.subspan(i, 1);
  }
  if (behind) words.back() = beside.behind;
  static constexpr int32_t consecutive[]{0, 1, 2, 3};
  if (row.positions.empty() && words.size() <= std::size(consecutive)) {
    return {words, std::span(consecutive).first(words.size())};
  }
  if (!before && !behind && !row.positions.empty()) return {words, row.positions};
  auto positions = pool.make_span<int32_t>(words.size());
  if (before) positions.front() = 0;
  for (size_t i = 0; i < count; ++i) positions[i + before] = row.position(i) + before;
  if (behind) positions.back() = count > 0 ? row.width() + before + 1 : before;
  return {words, positions};
}

PhraseQuery& Spelling::query(Query::Context& context, std::string_view field) const {
  auto& pool = context.pool;
  auto [words, positions] = slots(pool);
  PhraseQuery* made;
  if (std::ranges::any_of(words, [](auto slot) { return slot.size() > 1; })) made = pool.make<PhraseQuery>(pool, field, words, positions);
  else {
    auto terms = pool.make_span<std::string_view>(words.size());
    std::ranges::transform(words, terms.begin(), [](auto slot) { return slot.front(); });
    made = pool.make<PhraseQuery>(field, terms, positions);
  }
  auto& phrase = *made;
#ifndef NDEBUG
  if (context.logicalValidationActive()) phrase.validateLogical(context.planningContext());
#endif
  return phrase;
}

bool SpellingChoice::isFor(const TypedWords& words) const {
  if (!typed) return false;
  TypedWords before = *typed;
  before.rules.loosest = words.rules.loosest;
  before.rules.likelyFree = words.rules.likelyFree;
  return before.rules == words.rules && std::ranges::equal(before.groupCorrections, words.groupCorrections)
      && before.sameSynonyms(words)
      && std::ranges::equal(before.fields, words.fields) && std::ranges::equal(before.words, words.words)
      && std::ranges::equal(before.places, words.places, [](const auto& a, const auto& b) {
        return a.next == b.next && a.between == b.between;
      });
}

const Spellings& Spellings::choose(Query::Context& context, const TypedWords& typed, SpellingChoice* choice) {
  const Spellings* earlier = nullptr;
  if (choice && choice->isFor(typed)) {
    assert(choice->reader == &context.topReader);
    Reading loosest = choice->typed->rules.loosest;
    if (loosest == typed.rules.loosest && choice->typed->rules.likelyFree == typed.rules.likelyFree) return *choice->spellings;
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
