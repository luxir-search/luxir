// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cctype>
#include <cmath>
#include <deque>
#include <format>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <random>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <numeric>
#include <vector>

#include "luxir/index/NormsWriter.h"
#include "luxir/query/ClosenessSource.h"
#include "luxir/search/WordRows.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/MatchCounts.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/PrefixPair.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/QueryRegistry.h"
#include "luxir/query/QueryStats.h"
#include "luxir/query/Spellings.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/query/TypedLayout.h"
#include "luxir/query/TypedProximity.h"
#include "luxir/query/ValueIntervals.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/MembershipAsks.h"
#include "test/SchemaBuilder.h"
#include "test/TaskSpawnCounter.h"
#include "test/TestTermHeads.h"
#include "test/TypoOracle.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Oracle = TypoOracle;

// Words of few letters, so that many are a few edits, a mark or a space apart.
// Later ones are rarer, and the rarest are in no document.
struct Words {
  std::vector<std::string> all;
  std::discrete_distribution<size_t> common;

  static std::string letter(std::mt19937& rng) {
    static constexpr std::string_view LETTERS[] = {"a", "b", "c", "3", "e", "\u00e9", "e\u0301", "\u0436"};
    return std::string(LETTERS[rng() % (rng() % 4 == 0 ? std::size(LETTERS) : 5)]);
  }

  static std::string variant(std::mt19937& rng, const std::string& word) {
    std::u32string s = una::utf8to32u(word);
    static constexpr std::u32string_view MARKS = U"-'.\u2010\u2011\u2019";
    for (size_t n = 1 + rng() % 2; n > 0; n--) {
      size_t i = rng() % s.size();
      switch (rng() % 6) {
        case 0: if (s.size() > 1) s.erase(i, 1); break;
        case 1: s.insert(i, una::utf8to32u(letter(rng))); break;
        case 2: s.replace(i, 1, una::utf8to32u(letter(rng))); break;
        case 3: if (i > 0) std::swap(s[i - 1], s[i]); break;
        default: s.insert(i, 1, MARKS[rng() % MARKS.size()]);
      }
    }
    return una::utf32to8(s);
  }

  explicit Words(std::mt19937& rng) {
    while (all.size() < 60) {
      std::string word;
      if (all.size() < 12) {
        for (size_t n = 1 + rng() % 9; n > 0; n--) word += letter(rng);
      } else {
        word = all[rng() % all.size()];
        word = rng() % 4 == 0 ? word + all[rng() % 12] : variant(rng, word);
      }
      if (word.size() < 40 && std::ranges::find(all, word) == all.end()) all.push_back(word);
    }
    std::ranges::shuffle(all, rng);
    std::vector<double> weights;
    for (size_t i = 0; i < all.size(); i++) weights.push_back(i < 50 ? std::pow((double)i + 1, -1.5) : 0.0);
    common = std::discrete_distribution<size_t>(weights.begin(), weights.end());
  }

  const std::string& any(std::mt19937& rng) const { return all[rng() % all.size()]; }
  // One that some segments do not have, or none has.
  const std::string& rare(std::mt19937& rng) const { return all[40 + rng() % 20]; }

  // The most frequent one that can be cut in two.
  std::u32string frequent() const {
    for (const std::string& word : all) {
      if (auto whole = una::utf8to32u(word); whole.size() > 1) return whole;
    }
    return {};
  }

  // A word, or sometimes any of them in two pieces.
  std::vector<std::string> inDocument(std::mt19937& rng) {
    std::u32string word = una::utf8to32u(any(rng));
    if (word.size() < 2 || rng() % 8 != 0) return {all[common(rng)]};
    size_t at = 1 + rng() % (word.size() - 1);
    return {una::utf32to8(word.substr(0, at)), una::utf32to8(word.substr(at))};
  }
};

} // namespace

// Random documents in the engine and in the reference: three fields in several
// segments, one of them without the last field, and some documents deleted.
class TypoToleranceTest : public LuxirTest {
protected:
  static constexpr std::string_view FIELDS[] = {"title_w", "body_w", "note_w"};

  CollectionHelper helper{"main"};
  // --gtest_random_seed gives others. What is drawn by what a scorer returns, as in checkScorers,
  // has a generator of its own, so that a test goes on with the same numbers.
  std::mt19937 rng{(uint32_t)rng_seed};
  std::optional<Words> words;
  std::vector<Oracle::Document> docs;
  size_t perSegment = 0;  // documents, by indexDocs
  std::shared_ptr<IndexReader> reader;
  size_t matched = 0, corrected = 0, joined = 0, lacking = 0;  // by checkScorers
  size_t counted = 0;  // documents that lack words or have changed letters, by checkCounts
  // Texts in which two words touch, and in which they do not.
  const Oracle::Value asAn{{"as", 0}, {"an", 1}}, anAs{{"an", 0}, {"as", 1}};
  // The checks leave out deleted documents. A completion that comes from the filter cache does not
  // have them, but everything else does.
  bool livingOnly = false;

  void checkScorers(const Oracle::Query& q, const Oracle::Rules& limits = rules(nullptr));
  void checkHitsAbove(const Oracle::Query& q, const std::vector<Oracle::Match>& ranked, float floor);
  void checkCounts(Query::Context& context, const TypedPart& typed, int64_t places,
                   const std::function<std::optional<Oracle::Count>(int32_t)>& expected);
  void checkDecimalScorers(bool proximity);
  void checkTally(Query::Weight& weight, IndexReader::Segment& segment, const std::vector<int32_t>& docs,
                  const std::vector<float>& scores);
  void checkFactors(Query::Weight& weight, IndexReader::Segment& segment, const std::vector<int32_t>& docs,
                    const std::vector<float>& scores);
  void checkFloors(Query::Weight& weight, IndexReader::Segment& segment, const std::vector<int32_t>& docs,
                   const std::vector<float>& scores);
  void checkLimits(Query::Weight& weight, IndexReader::Segment& segment, const std::vector<int32_t>& docs,
                   const std::vector<float>& scores);

  void indexFormsInPlaces(bool withHoles = false);

  // Indexes the reference's documents and deletes the ones it calls deleted.
  void indexDocs(size_t perSegment, bool withHoles = false) {
    this->perSegment = perSegment;
    helper.clear();
    if (withHoles) proximitySchema();
    helper.getIndexWriter()->setMergeFactor(100);  // a merge would forget the deleted ones
    std::vector<Doc> segment;
    for (size_t i = 0; i < docs.size(); i++) {
      docs[i].segment = (int32_t)(i / perSegment);
      Doc& indexed = segment.emplace_back(flatdoc("id", std::to_string(i), "cat_s", i % 3 == 0 ? "x" : "y",
                                                  "factor_i", factorOf(i)));
      if (auto group = groupOf(i)) indexed.push_back({"group_i", *group});
      for (const auto& [field, values] : docs[i].fields) {
        if (!withHoles) {
          std::string text;
          for (const auto& token : values.at(0)) text += (text.empty() ? "" : " ") + token.text;
          indexed.push_back({field, text});
          continue;
        }
        std::vector<std::string> strings;
        for (size_t v = 0; v < values.size(); ++v) {
          auto& text = strings.emplace_back();
          const auto& value = values[v];
          auto append = [&](std::string_view term) {
            if (!text.empty()) text += ' ';
            text += term;
          };
          int32_t position = 0;
          for (const auto& token : value) {
            while (position < token.position) {
              append("the");
              ++position;
            }
            append(token.text);
            ++position;
          }
          auto bounds = docs[i].intervals.find(field);
          if (bounds != docs[i].intervals.end()) {
            while (position++ < bounds->second[v].end) append("the");
          }
        }
        indexed.push_back({field, std::move(strings)});
      }
      if (i % perSegment != perSegment - 1 && i != docs.size() - 1) continue;
      ASSERT_TRUE(helper.indexAll(segment, UpdateMessage::COMMIT).success);
      segment.clear();
    }
    std::vector<std::string> deleted;
    for (size_t i = 0; i < docs.size(); i++) {
      if (docs[i].deleted) deleted.push_back(std::to_string(i));
    }
    if (!deleted.empty()) helper.deleteByIds(deleted, UpdateMessage::COMMIT);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ((docs.size() + perSegment - 1) / perSegment, reader->segments().size());
  }

  // The direct scorer APIs expose raw postings, and a cached prefix or filter live sets.
  void setFilterCache(FilterCacheConfig config) {
    auto& readers = helper.getIndexWriter()->snapshots.readers;
    readers.testSetFilterCache(std::make_shared<FilterCache>(config));
    reader = readers.getReader();
  }

  void indexUncached(size_t segmentSize, bool withHoles = false) {
    indexDocs(segmentSize, withHoles);
    setFilterCache({.maxBytes = 0});
  }

  void indexProximityScorers(size_t segmentSize) { indexUncached(segmentSize, true); }

  static int64_t factorOf(size_t doc) { return 1LL << (doc * 5 % 7 % 4); }
  static std::optional<int64_t> groupOf(size_t doc) { return doc % 4 == 3 ? std::nullopt : std::optional((int64_t)(doc * 7 % 23)); }

  // One field has the forms of a stemmer's, the other the words themselves.
  void indexTitlesAndBodies() {
    for (auto [title, body] : {std::pair("sumer", "summers"), {"sumer", "summer's"}, {"sumr", "sumers"}, {"winter", "winters"},
                               {"summerswinter", "summers-winters"}}) {
      docs.push_back({.fields = {{"title_w", {{{title, 0}}}}, {"body_w", {{{body, 0}}}}}});
    }
    indexDocs(3);
  }

  // The last segment is the smallest, as the newest one mostly is.
  void indexRandom(size_t segments, size_t perSegment) {
    words.emplace(rng);
    docs.assign(segments * perSegment - (segments > 1 ? perSegment / 3 : 0), {});
    for (size_t i = 0; i < docs.size(); i++) {
      docs[i].deleted = rng() % 6 == 0;
      for (size_t f = 0; f < (i < perSegment ? 2 : 3); f++) {
        if (rng() % 3 != 0) write(docs[i], FIELDS[f], 12);
      }
    }
    indexDocs(perSegment);
  }

  void write(Oracle::Document& doc, std::string_view field, size_t mostWords) {
    auto& value = doc.fields[std::string(field)].emplace_back();
    for (size_t n = 1 + rng() % mostWords; n > 0; n--) {
      for (std::string& word : words->inDocument(rng)) value.push_back({std::move(word), (int32_t)value.size()});
    }
  }

  // One segment of so many windows that not all are looked at together. Most documents are
  // in a few places, each with texts of its own length: elsewhere there is nothing that
  // is among the best, and little to count.
  void indexFarApart() {
    words.emplace(rng);
    docs.assign(35000 + rng() % 30000, {});
    std::vector<size_t> longest(docs.size());
    for (size_t i = 0; i < docs.size(); i += 1 + rng() % 400) longest[i] = 20;
    for (int n = 0; n < 5; n++) {
      size_t from = rng() % docs.size(), to = std::min(docs.size(), from + 1 + rng() % 800);
      std::fill(longest.begin() + (ptrdiff_t)from, longest.begin() + (ptrdiff_t)to, 1 + rng() % 12);
    }
    for (size_t i = 0; i < docs.size(); i++) {
      if (longest[i] == 0) continue;
      docs[i].deleted = rng() % 6 == 0;
      for (auto field : FIELDS) {
        if (rng() % 3 != 0) write(docs[i], field, longest[i]);
      }
    }
    indexDocs(docs.size());
  }

  Oracle::Query randomQuery(size_t places) {
    static constexpr Oracle::Link LINKS[] = {Oracle::Link::SPACE, Oracle::Link::SPACE,
                                             Oracle::Link::HYPHEN, Oracle::Link::BARRIER};
    static constexpr float WEIGHTS[] = {3.0f, 0.7f, 1.0f, 2.5f};
    Oracle::Query q;
    int32_t position = 0;
    for (size_t i = 0; i < places; i++) {
      q.places.push_back({words->any(rng), position, LINKS[rng() % 4]});
      position += rng() % 8 == 0 ? 2 : 1;
    }
    if (places > 1 && rng() % 4) {
      // Two neighbors that are a word if written together.
      std::u32string whole;
      while (whole.size() < 2) whole = una::utf8to32u(words->any(rng));
      size_t at = rng() % (places - 1), half = 1 + rng() % (whole.size() - 1);
      q.places[at].word = una::utf32to8(whole.substr(0, half));
      q.places[at + 1].word = una::utf32to8(whole.substr(half));
      q.places[at].next = LINKS[rng() % 3];
    }
    size_t fields = 1 + rng() % 3;
    for (size_t f = 0; f < fields; f++) {
      q.fields.push_back({.name = std::string(FIELDS[(f + rng() % 2) % 3]), .weight = WEIGHTS[rng() % 4]});
      if (f > 0 && q.fields[f].name == q.fields[f - 1].name) q.fields.pop_back(), fields = f;
    }
    if (rng() % 8 == 0) q.fields.push_back({.name = "missing_w"});
    if (rng() % 4 == 0) q.lengths = std::pair(2 + (int32_t)(rng() % 3), 4 + (int32_t)(rng() % 4));
    if (rng() % 4 == 0) q.loosest = (Oracle::Reading)(rng() % 3);
    q.replaceMissing = rng() % 8 != 0;
    for (auto& place : q.places) place.needed = rng() % 8 == 0;
    for (size_t i = 1; i + 1 < places; i++) {
      bool inside = q.places[i - 1].next != Oracle::Link::BARRIER && q.places[i].next != Oracle::Link::BARRIER;
      q.places[i].between = inside && !q.places[i - 1].between && rng() % 3 == 0;
      if (q.places[i].between && rng() % 2) q.places[i].word = words->rare(rng);
    }
    if (rng() % 3 == 0) q.minMatch = 1 + (int32_t)(rng() % places);
    else if (rng() % 2) q.omissions = 1 + (int32_t)(rng() % 2);
    return q;
  }

  // Of the factors that a query can have also those that hardly change anything, and
  // those that leave next to nothing of a score or are all that counts.
  void randomFactors(Oracle::Query& q) {
    auto any = [&](std::initializer_list<float> from) { return from.begin()[rng() % from.size()]; };
    float spacing = any({1.0f, 0.9f, 0.5f, 0.1f, 1e-20f, 1e-38f, 1e-42f});
    float missing = any({1.0f, 0.9f, 0.5f, 0.1f, 1e-15f, 3e-22f});
    q.factors = {.readings = {1.0f, spacing, std::min(spacing, any({1.0f, 0.8f, 0.2f, 1e-3f, 1e-37f, 1e-44f}))},
                 .lacking = {1.0f, missing, (float)((double)missing * missing)},
                 .wholeWord = any({1.0f, 1.1f, 2.0f, 50.0f, 1e6f, 1e30f})};
  }

  static void randomPrefixLengthWeights(Oracle::Query& q, std::mt19937& random) {
    constexpr float weights[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
    for (auto& field : q.fields) field.prefixLengthWeight = weights[random() % std::size(weights)];
  }

  using Kind = TypedWords::Word::Kind;

  // The words as the engine takes them. It borrows the query's strings.
  struct Typed {
    std::vector<TypedWords::Place> places;
    std::vector<TypedWords::Field> fields;
    std::vector<TypedWords::Corrections> corrections;
    std::deque<std::string> together;
    std::vector<TypedWords::Word> written;
    TypedWords words;

    Typed(const Oracle::Query& q, const Oracle::Rules& rules) {
      auto groups = Oracle::spellingGroups(q.fields);
      fields.resize(q.fields.size());
      for (size_t g = 0; g < groups.size(); ++g) {
        for (size_t f : groups[g]) {
          const auto& field = q.fields[f];
          fields[f] = {.name = field.name, .weight = field.weight, .group = (int32_t)g,
                       .prefixLengthWeight = field.prefixLengthWeight};
        }
        corrections.push_back({.lengths = q.lengths, .off = !q.fields[groups[g].front()].typos});
      }
      if (std::ranges::none_of(corrections, &TypedWords::Corrections::off)) corrections.clear();
      for (int32_t i = 0; i < (int32_t)q.places.size(); i++) {
        const auto& p = q.places[(size_t)i];
        auto& place = places.emplace_back();
        place.next = (TypedWords::Link)p.next;
        place.needed = p.needed;
        place.between = p.between;
        for (size_t g = 0; g < groups.size(); ++g) {
          const auto& field = q.fields[groups[g].front()];
          bool unfinished = p.unfinished && field.complete;
          written.push_back({.form = p.word, .group = (int32_t)g, .first = i,
                             .kind = field.value ? Kind::VALUE : Kind::TYPED, .unfinished = unfinished});
          if (i == 0 || field.value) continue;
          const auto& before = q.places[(size_t)i - 1];
          if (before.next == Oracle::Link::BARRIER || before.position + 1 != p.position) continue;
          written.push_back({.form = together.emplace_back(before.word + p.word), .group = (int32_t)g,
                             .first = i - 1, .places = 2, .kind = Kind::JOIN,
                             .mark = (int32_t)before.word.size(), .unfinished = unfinished});
        }
      }
      for (auto [place, count] : Oracle::letterRuns(q.places)) {
        std::string word;
        for (int32_t i = place; i < place + count; i++) word += q.places[(size_t)i].word;
        for (size_t g = 0; g < groups.size(); g++) {
          const auto& field = q.fields[groups[g].front()];
          if (field.value) continue;
          written.push_back({.form = together.emplace_back(word), .group = (int32_t)g, .first = place, .places = count,
                             .kind = Kind::JOIN});
        }
      }
      words = {places, fields, written, {.corrections = {.lengths = q.lengths}, .common = rules.common, .splitCount = rules.splitCount,
                                         .splitShare = rules.splitShare, .commonSplitShare = rules.commonSplitShare,
                                         .commonSplitRatio = rules.commonSplitRatio,
                                         .commonSplitLetters = rules.commonSplitLetters, .begunSplitCount = rules.begunSplitCount,
                                         .begunSplitShare = rules.begunSplitShare, .everydayCount = rules.everydayCount,
                                         .everydayShare = rules.everydayShare, .loosest = (Reading)q.loosest,
                                         .replaceMissing = q.replaceMissing, .likelyFree = q.foundNone,
                                         .factors = {q.factors.readings, q.factors.lacking, q.factors.wholeWord}}, corrections};
    }
  };

  struct Geometry {
    std::vector<TypedLayout::Run> runs;
    std::vector<TypedLayout::Word> positions;
    TypedLayout layout;

    Geometry(const Oracle::Query& q, std::span<const TypedWords::Word> words) {
      for (size_t i = 0, end; i < q.places.size(); i = end) {
        const auto& first = q.places[i];
        end = i + 1;
        if (first.pipe) continue;
        while (end < q.places.size() && !q.places[end].pipe && !q.places[end - 1].runBreak
               && q.places[end - 1].next != Oracle::Link::BARRIER) ++end;
        const auto& last = q.places[end - 1];
        runs.push_back({0, (int32_t)i, (int32_t)end, last.position - first.position + first.leading + 1 + last.trailing});
      }
      for (const auto& word : words) {
        auto run = std::ranges::find_if(runs, [&](const auto& r) {
          return word.group == r.group && r.firstPlace <= word.first && word.end() <= r.endPlace;
        });
        if (run == runs.end()) {
          positions.emplace_back();
          continue;
        }
        const auto& first = q.places[(size_t)run->firstPlace];
        int32_t start = first.position - first.leading;
        positions.push_back({(int32_t)(run - runs.begin()), q.places[(size_t)word.first].position - start,
                             q.places[(size_t)word.end() - 1].position - start,
                             word.kind == Kind::JOIN ? TypedLayout::Origin::JOIN : TypedLayout::Origin::ORIGINAL});
      }
      layout = {runs, positions};
    }
  };

  void proximitySchema() {
    static constexpr std::string_view schema = R"({"fields":{
      "title_w":{"type":"text","multi":"array","endpos":true,"analyzer":{"tokenizer":"unicode_word",
         "filters":["lowercase",{"name":"stop","params":{"words":["of","the"]}}]}},
      "body_w":{"type":"text","multi":"array","analyzer":{"tokenizer":"unicode_word",
         "filters":["lowercase",{"name":"stop","params":{"words":["of","the"]}}]}},
      "note_w":{"type":"text","multi":"array","endpos":true,"analyzer":{"tokenizer":"unicode_word",
         "filters":["lowercase",{"name":"stop","params":{"words":["of","the"]}}]}},
      "cat_s":{"type":"string"},"factor_i":{"type":"int"},"group_i":{"type":"int"}
    }})";
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, schema, arena, &error)) << error;
    helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }

  void proximityFields(Oracle::Query& q) const {
    q.closeness = 1.0f;
    for (auto& field : q.fields) {
      bool ends = field.name != "body_w";
      field.begun = ends;
      field.start = field.whole = ends ? 0.25f : 0.0f;
      size_t values = 0;
      size_t tokens = 0;
      for (const auto& doc : docs) {
        auto found = doc.fields.find(field.name);
        if (found == doc.fields.end()) continue;
        values += ends ? found->second.size() : 1;
        for (const auto& value : found->second) tokens += value.size();
      }
      field.closeness = tokens > 0 ? (float)std::min(1.0, std::sqrt(8.0 * (double)values / (double)tokens)) : 1.0f;
    }
  }

  // The two words that stand for one. Empty for none.
  std::string splitOf(std::string_view word, int64_t sample = 32768, int64_t splitCount = 5000,
                      std::vector<TypedWords::Field> fields = {{"body_w"}}, std::vector<int64_t>* docFreq = nullptr) {
    std::vector<TypedWords::Place> places(1);
    std::vector<TypedWords::Word> words{{word}};
    MemPool pool;
    Query::Context context(pool, *reader);
    TypedWords typed{places, fields, words, {.splitCount = splitCount, .splitSample = sample}};
    auto spellings = Spellings::choose(context, typed).edges[0].spellings;
    auto split = std::ranges::find(spellings, Spelling::Kind::SPLIT, &Spelling::kind);
    if (split == spellings.end()) return {};
    if (docFreq) docFreq->assign(split->docFreq.begin(), split->docFreq.end());
    return std::string(split->term) + " " + std::string(split->second);
  }

  // An unfinished word as a word and a beginning: the first one, and by field the documents that have
  // them together. The largest sample has 16 blocks.
  std::pair<std::string, std::vector<int64_t>> begunSplitOf(std::string_view word, std::vector<Oracle::Field> fields) {
    Oracle::Query q{.places = {{.word = std::string(word), .unfinished = true}}, .fields = std::move(fields)};
    Typed typed(q, {.splitCount = 5000});
    typed.words.rules.splitSample = 16 * Postings::DOCS_BLOCK_SIZE;
    MemPool pool;
    Query::Context context(pool, *reader);
    const auto& spellings = Spellings::choose(context, typed.words).edges.front().spellings;
    auto split = std::ranges::find(spellings, Spelling::Kind::SPLIT, &Spelling::kind);
    if (split == spellings.end()) return {};
    return {std::string(split->term), {split->docFreq.begin(), split->docFreq.end()}};
  }

  // Low enough that some words are too common to be split.
  static Oracle::Rules rules(std::mt19937* random = nullptr) {
    Oracle::Rules rules{.common = 3, .splitCount = 10, .splitShare = 8, .begunSplitCount = 2, .begunSplitShare = 25};
    if (random) {
      rules.commonSplitShare = 2 + (*random)() % 3;
      rules.commonSplitRatio = 1 + (*random)() % 3;
      rules.commonSplitLetters = 2 + (*random)() % 2;
    }
    return rules;
  }
};

namespace {

int64_t writtenCount(const Spellings::Edge& edge) {
  int64_t count = 0;
  for (const auto& s : edge.spellings) {
    if (s.kind == Spelling::Kind::TYPED) count = std::max(count, s.count);
  }
  return count;
}

void expectSame(const Oracle::Unit& expected, const Spellings::Edge& actual, Reading loosest) {
  SCOPED_TRACE(expected.word);
  EXPECT_EQ(expected.place, actual.first);
  EXPECT_EQ(expected.places, actual.places);
  if (expected.places > 1 && expected.spellings.front().join) {
    EXPECT_EQ(expected.count > 0, writtenCount(actual) > 0);
  } else {
    EXPECT_EQ(expected.spellings.front().rawCount, writtenCount(actual));
  }
  EXPECT_EQ(expected.candidates, actual.candidates);
  // Neighbors that nowhere stand side by side may be there.
  auto isMissing = [](const Spelling& s) { return s.kind == Spelling::Kind::NEIGHBORS; };
  size_t more = (size_t)std::ranges::count_if(actual.spellings, isMissing);
  // Rows that stand nowhere beside their neighbor may be left out, field by field.
  size_t absent = 0;
  for (const Oracle::Spelling& e : expected.spellings) {
    SCOPED_TRACE(e.word);
    if (e.kind == Oracle::Kind::NEIGHBORS) {
      auto at = std::ranges::find_if(actual.spellings, [&](const Spelling& s) {
        if (!isMissing(s) || s.begun == e.begun.empty() || (int)s.from != (int)e.from) return false;
        if (s.begun) return s.term == *e.before.begin() && s.second == e.begun;
        return std::ranges::is_permutation(s.beside.before, e.before) && std::ranges::is_permutation(s.beside.behind, e.behind);
      });
      ASSERT_NE(at, actual.spellings.end());
      EXPECT_EQ(1, at->spacing);
      EXPECT_LE(at->from, loosest);
      for (size_t f = 0; f < e.docFreq.size(); f++) EXPECT_TRUE(e.docFreq[f] == 0 || at->docFreq[f] > 0) << f;
      more--;
      continue;
    }
    auto nowhere = [&](size_t f) { return !e.nowhere.empty() && e.nowhere[f]; };
    auto kind = e.kind == Oracle::Kind::TYPED ? Spelling::Kind::TYPED
        : e.kind == Oracle::Kind::SPLIT ? Spelling::Kind::SPLIT
        : e.kind == Oracle::Kind::MARK ? Spelling::Kind::MARK : Spelling::Kind::CORRECTION;
    auto at = std::ranges::find_if(actual.spellings, [&](const Spelling& s) {
      return s.term == e.word && s.second == e.second && s.kind == kind && s.inner.empty() == (e.letters.size() < 3)
          && std::ranges::is_permutation(e.neighborFirst ? s.beside.before : s.beside.behind, e.neighbors)
          && (e.neighborFirst ? s.beside.behind : s.beside.before).empty()
          && s.begun == e.beginning && (e.neighbors.empty() || (int)s.from == (int)e.from);
    });
    if (at == actual.spellings.end()) {
      for (size_t f = 0; f < e.docFreq.size(); f++) ASSERT_TRUE(e.docFreq[f] == 0 || nowhere(f)) << f;
      absent++;
      continue;
    }
    const Spelling& a = *at;
    EXPECT_EQ(e.edits, a.edits);
    EXPECT_EQ(e.discount, a.discount);
    if (e.join || e.kind == Oracle::Kind::MARK) {
      EXPECT_EQ(e.count > 0, a.count > 0);
    } else if (!e.neighbors.empty()) {
      EXPECT_EQ(std::ranges::max(a.docFreq), a.count);
    } else if (e.kind == Oracle::Kind::SPLIT) {
      EXPECT_EQ(e.count, a.count);
    } else {
      EXPECT_EQ(e.rawCount, a.count);
    }
    for (size_t f = 0; f < e.docFreq.size(); f++) {
      SCOPED_TRACE(std::format("kind {}, field {}", (int)kind, f));
      if (nowhere(f) && a.in(f) == Spelling::Presence::ABSENT) continue;
      if (e.docFreq[f] == 0) EXPECT_EQ(Spelling::Presence::ABSENT, a.in(f));
      else EXPECT_EQ(e.docFreq[f], actual.scoredDocFreq(a, f));
    }
    EXPECT_EQ((int)e.from, (int)a.from);
    EXPECT_LE(a.from, loosest);
  }
  EXPECT_EQ(expected.spellings.size(), actual.spellings.size() - more + absent);
}

// The reference's units in the order of the engine's edges.
void expectSame(const Oracle& expected, size_t places, const Spellings& actual, Reading loosest = Reading::CORRECTED) {
  auto edge = actual.edges.begin();
  for (size_t p = 0; p < places; p++) {
    ASSERT_NE(edge, actual.edges.end());
    expectSame(expected.word(p), *edge++, loosest);
    if (p > 0 && expected.join(p - 1)) {
      ASSERT_NE(edge, actual.edges.end());
      expectSame(*expected.join(p - 1), *edge++, loosest);
    }
    for (size_t first = p; first-- > 0;) {
      for (const auto& letters : expected.joinsOfLetters(first)) {
        if (first + (size_t)letters.places != p + 1) continue;
        ASSERT_NE(edge, actual.edges.end());
        expectSame(letters, *edge++, loosest);
      }
    }
  }
  EXPECT_EQ(edge, actual.edges.end());
}

// By field the documents of a spelling, but none for a row that is nowhere. Whether that is known,
// and it is left out, depends on what the filter cache has.
std::vector<int64_t> docFreqOf(Query::Context& context, const TypedWords& typed, const Spelling& s) {
  std::vector<int64_t> docFreq(s.docFreq.begin(), s.docFreq.end());
  if (s.kind != Spelling::Kind::SPLIT || s.begun) return docFreq;
  for (size_t f = 0; f < docFreq.size(); f++) {
    if (docFreq[f] == 0) continue;
    auto* phrase = s.query(context, typed.fields[f].name).createWeight(context, 0);
    bool found = false;
    for (auto& segment : context.topReader.segments()) {
      auto* scorer = phrase->createScorer(context.pool, segment);
      auto* live = segment.liveDocSet();
      if (!scorer) continue;
      for (int32_t doc; !found && (doc = scorer->next()) != PostingsReader::END;) found = !live || live->get(doc);
    }
    if (!found) docFreq[f] = 0;
  }
  return docFreq;
}

void expectSame(IndexReader& reader, const TypedWords& typed, const Spellings& expected, const Spellings& actual) {
  MemPool pool;
  Query::Context context(pool, reader);
  auto spellingsOf = [&](const Spellings::Edge& edge) {
    std::vector<std::pair<Spelling, std::vector<int64_t>>> all;
    for (const Spelling& s : edge.spellings) {
      auto docFreq = docFreqOf(context, typed, s);
      const bool nowhere = std::ranges::max(docFreq) == 0 && std::ranges::max(s.docFreq) > 0;
      if (!nowhere) all.emplace_back(s, docFreq);
    }
    return all;
  };
  ASSERT_EQ(expected.edges.size(), actual.edges.size());
  for (size_t i = 0; i < expected.edges.size(); i++) {
    const auto& e = expected.edges[i];
    const auto& a = actual.edges[i];
    SCOPED_TRACE(i);
    EXPECT_EQ(e.first, a.first);
    EXPECT_EQ(e.places, a.places);
    EXPECT_EQ(e.candidates, a.candidates);
    EXPECT_TRUE(std::ranges::equal(e.correctionDocFreq, a.correctionDocFreq));
    const auto left = spellingsOf(e), right = spellingsOf(a);
    ASSERT_EQ(left.size(), right.size());
    for (size_t j = 0; j < left.size(); j++) {
      const auto& [s, docs] = left[j];
      const auto& [t, sameDocs] = right[j];
      SCOPED_TRACE(s.term);
      EXPECT_TRUE(s.beside == t.beside);
      EXPECT_TRUE(std::ranges::equal(s.inner, t.inner));
      EXPECT_TRUE(std::ranges::equal(s.positions, t.positions));
      EXPECT_EQ(std::tie(s.term, s.second, s.group, s.kind, s.from, s.edits,
                         s.spacing, s.atCaret, s.discount),
                std::tie(t.term, t.second, t.group, t.kind, t.from, t.edits,
                         t.spacing, t.atCaret, t.discount));
      EXPECT_EQ(docs, sameDocs);
      if (std::ranges::equal(s.docFreq, t.docFreq)) {
        EXPECT_EQ(s.count, t.count);
      }
    }
  }
}

// A new query and planning context for each step. What the steps share is charged and
// reported beside the context, which counts for the last one only.
struct SpellingSteps {
  struct Warnings final : ExecutionWarnings {
    std::vector<ExecutionWarning> all;
    void warnOnce(std::string_view code, std::string_view message) override { all.push_back({std::string(code), std::string(message)}); }
  };
  IndexReader& reader;
  MultiTermBudget budget;
  Warnings warnings;
  MemPool pool;
  SpellingChoice choice{budget, warnings};
  std::shared_ptr<FilterCache::UseRegistry> uses;  // the steps of a list share it
  int32_t step = 0;

  SpellingSteps(IndexReader& reader, int64_t limit = 0) : reader(reader), budget({.maxTermsExamined = limit}) {}

  const Spellings& next(TypedWords typed, bool share = true, std::vector<std::string>* notes = nullptr) {
    if (step == 0) {
      typed.rules.loosest = std::min(typed.rules.loosest, Reading::SPACING);
      typed.rules.likelyFree = false;
    }
    auto* query = pool.make<TypoQuery>(typed, 0.0f, 0, step++, share ? &choice : nullptr);
    MultiTermBudget other(budget.getLimits());
    std::vector<api::Warning> reported;
    Query::Context context(pool, reader, share ? &other : &budget, &reported, {}, uses);
    context.planningContext().proofNotes = notes;
    uses = context.filterUses;
    const auto& chosen = query->spellings(context);
    EXPECT_EQ(0, other.termsExamined());
    EXPECT_TRUE(!share || reported.empty());
    return chosen;
  }
};

// Each step takes over from the one before it what it would have chosen alone.
void expectSameSteps(IndexReader& reader, const TypedWords& typed) {
  SpellingSteps shared(reader), fresh(reader);
  for (int32_t step = 0; step < 3; step++) {
    SCOPED_TRACE(step);
    expectSame(reader, typed, fresh.next(typed, false), shared.next(typed));
  }
}

} // namespace

TEST_F(TypoToleranceTest, spellings) {
  SmallTermHeads tables;
  size_t splits = 0, marks = 0, corrections = 0, joins = 0;
  for (int round = 0; round < 8; round++) {
    indexRandom(1 + (size_t)round % 4, 60);
    if (round >= 4) tables.build(*reader);
    for (int i = 0; i < 40; i++) {
      auto q = randomQuery(1 + rng() % 4);
      q.foundNone = rng() % 2;
      Typed typed(q, rules());
      MemPool pool;
      Query::Context context(pool, *reader);
      const Spellings& spellings = Spellings::choose(context, typed.words);
      expectSame(Oracle(docs, q, rules()), q.places.size(), spellings, typed.words.rules.loosest);
      for (const auto& edge : spellings.edges) {
        joins += edge.places == 2 && writtenCount(edge) > 0;
        for (const Spelling& s : edge.spellings) {
          splits += s.kind == Spelling::Kind::SPLIT;
          marks += s.kind == Spelling::Kind::MARK;
          corrections += s.kind == Spelling::Kind::CORRECTION;
        }
      }
    }
  }
  EXPECT_GT(splits, 10u);
  EXPECT_GT(marks, 20u);
  EXPECT_GT(corrections, 50u);
  EXPECT_GT(joins, 10u);
}

TEST_F(TypoToleranceTest, commonSplitsAgainstTheOracle) {
  docs.resize(36);
  for (size_t i = 0; i < docs.size(); ++i) {
    auto& doc = docs[i];
    auto& body = doc.fields["body_w"].emplace_back();
    body = i < 6 ? asAn : anAs;
    if (i < 5) body.push_back({"asan", 2});
    if (i < 9) doc.fields["note_w"] = {body};
    if (i >= 4 && i < 9) {
      doc.fields["title_w"] = {{{"a", 0}, {"san", 1}}};
      body.push_back({"a", 3});
      body.push_back({"san", 4});
    }
    body.push_back({i < 9 ? "to" : "be", 5});
    body.push_back({i < 9 ? "be" : "to", 6});
    if (i == 0) body.push_back({"tobe", 7});
    if (i >= 12 && i < 14) doc.fields["title_w"] = {asAn};
    doc.deleted = i == 4 || i % 11 == 10;
  }
  indexDocs(12);
  int kept = 0, refused = 0, titles = 0;
  for (int i = 0; i < 12; ++i) {
    auto policy = rules(&rng);
    for (auto [word, apart] : {std::pair<std::string, bool>{"asan", false}, {"asan", true}, {"tobe", false}, {"tobe", true}}) {
      // Apart, note_w has spellings of its own, but its words count for the same split.
      Oracle::Query q{.places = {{word}}, .fields = {{.name = "note_w", .complete = !apart}, {"body_w"}, {"title_w"}},
                      .loosest = Oracle::Reading::SPACING};
      Typed typed(q, policy);
      Oracle expected(docs, q, policy);
      MemPool pool;
      Query::Context context(pool, *reader);
      const auto& result = Spellings::choose(context, typed.words);
      if (!apart) expectSame(expected, 1, result, typed.words.rules.loosest);
      auto splits = [](const auto& spellings, auto kind, auto word) {
        std::map<std::string, std::vector<int64_t>> out;
        for (const auto& s : spellings) {
          if (s.kind != kind) continue;
          auto& docs = out[std::string(s.*word)];
          docs.resize(s.docFreq.size());
          std::ranges::transform(docs, s.docFreq, docs.begin(), std::ranges::max);
        }
        return out;
      };
      auto found = splits(expected.word(0).spellings, Oracle::Kind::SPLIT, &Oracle::Spelling::word);
      EXPECT_EQ(found, splits(result.edges[0].spellings, Spelling::Kind::SPLIT, &Spelling::term));
      auto split = found.find(word == "tobe" ? "to" : "as");
      bool inBody = split != found.end() && split->second[1] > 0;
      EXPECT_EQ(word == "tobe" || policy.commonSplitRatio == 1, inBody);
      kept += inBody;
      refused += !inBody;
      bool inTitle = split != found.end() && split->second[2] > 0;
      EXPECT_EQ(word == "asan" && (policy.commonSplitRatio == 1 || policy.commonSplitLetters == 2), inTitle);
      titles += !inBody && inTitle;
    }
  }
  EXPECT_GT(titles, 0);
  EXPECT_GT(kept, 0);
  EXPECT_GT(refused, 0);
}

// The first step corrects only what is nowhere.
TEST_F(TypoToleranceTest, sharedSpellings) {
  for (auto term : {"summer", "summers", "summer's", "winters", "wintery", "summerwinter", "ice", "cream", "icecreams",
                    "redblue", "red-blue", "red", "blue", "red.green", "red.greens"}) {
    docs.push_back({.fields = {{"body_w", {{{term, 0}}}}, {"title_w", {{{term, 0}}}}}});
  }
  docs.push_back({.fields = {{"body_w", {{{"ice", 0}, {"cream", 1}}}}}});
  indexDocs(7);
  Oracle::Query q{.places = {{"summer", 0}, {"summer", 1}, {"winter", 2}, {"icecream", 3},
                             {"red", 4, Oracle::Link::HYPHEN}, {"blue", 5}},
                  .fields = {{.name = "body_w"}, {.name = "title_w"}}, .lengths = std::pair(5, 9)};
  Typed typed(q, rules());
  for (int variant = 0; variant < 4; variant++) {
    SCOPED_TRACE(variant);
    if (variant == 1) {  // two groups
      auto other = typed.written;
      std::ranges::find(other, std::string_view("winter"), &TypedWords::Word::form)->form = "winters";
      for (auto& word : other) word.group = 1;
      typed.written.append_range(other);
      typed.fields[1].group = 1;
      typed.words.words = typed.written;
    } else if (variant == 2) {  // a word over a point, which is nowhere
      typed.places[4].next = TypedWords::Link::POINT;
      typed.written.push_back({.form = "red.blue", .first = 4, .places = 2});
      typed.words.words = typed.written;
    } else if (variant == 3) {  // and one that is somewhere
      typed.written.back().form = "red.green";
      typed.words.words = typed.written;
    }
    SpellingSteps shared(*reader), fresh(*reader);
    const auto& first = shared.next(typed.words);
    expectSame(*reader, typed.words, fresh.next(typed.words, false), first);
    const auto& second = shared.next(typed.words);
    expectSame(*reader, typed.words, fresh.next(typed.words, false), second);
    const auto& third = shared.next(typed.words);
    EXPECT_EQ(&second, &third);
    expectSame(*reader, typed.words, fresh.next(typed.words, false), third);
    if (variant >= 2) {
      auto over = std::ranges::find(second.edges, typed.written.back().form, [](const auto& e) { return e.spellings[0].term; });
      ASSERT_NE(second.edges.end(), over);
      EXPECT_EQ(variant == 3, writtenCount(*over) > 0);
      EXPECT_LT(1u, over->spellings.size());
    }
    if (variant == 0) {
      expectSame(Oracle(docs, q, rules()), q.places.size(), second);
      q.loosest = Oracle::Reading::SPACING;
      expectSame(Oracle(docs, q, rules()), q.places.size(), first, Reading::SPACING);
    }
  }
  SpellingSteps changed(*reader), fresh(*reader);
  changed.next(typed.words);
  fresh.next(typed.words, false);
  typed.words.rules.replaceMissing = false;
  expectSame(*reader, typed.words, fresh.next(typed.words, false), changed.next(typed.words));
}

// The query cache keeps what was chosen for a finished word. Another request with the word takes
// it over, in any text, but not from a reader that has other documents. An older reader keeps nothing.
TEST_F(TypoToleranceTest, chosenWordsAreKept) {
  SkipStatsScope stats;
  int64_t examined[2] = {};
  for (int round = 0; round < 12; round++) {
    SCOPED_TRACE(round);
    indexRandom(1 + (size_t)round % 4, 60);
    setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
    auto other = reader;
    std::vector<std::string> some;
    for (size_t d = 0; d < docs.size(); d++) if (rng() % 9 == 0) some.push_back(std::to_string(d));
    helper.deleteByIds(some, UpdateMessage::COMMIT);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(other->filterCache(), reader->filterCache());
    std::vector<std::string> before;
    bool newest = true;
    for (int i = 0; i < 40; i++) {
      if (rng() % 2) {
        std::swap(reader, other);
        newest = !newest;
      }
      auto q = randomQuery(1 + rng() % 4);
      q.foundNone = rng() % 2;
      for (auto& place : q.places) if (!before.empty() && rng() % 2) place.word = before[rng() % before.size()];
      for (const auto& place : q.places) before.push_back(place.word);
      q.places.back().unfinished = rng() % 4 == 0;
      SCOPED_TRACE(i);
      Typed typed(q, rules());
      SpellingSteps fresh(*reader);
      fresh.uses = std::make_shared<FilterCache::UseRegistry>((FilterCache*)nullptr, *reader);
      std::vector<const Spellings*> expected;
      for (int step = 0; step < 3; step++) expected.push_back(&fresh.next(typed.words));
      for (auto& sum : examined) {
        SpellingSteps kept(*reader);
        int64_t from = SkipStats::typoTermsExamined;
        std::vector<const Spellings*> steps;
        for (int step = 0; step < 3; step++) steps.push_back(&kept.next(typed.words));
        if (newest) sum += SkipStats::typoTermsExamined - from;
        for (size_t step = 0; step < 3; step++) {
          SCOPED_TRACE(step);
          expectSame(*reader, typed.words, *expected[step], *steps[step]);
          for (auto [e, a] : std::views::zip(expected[step]->edges, steps[step]->edges)) {
            for (auto [s, t] : std::views::zip(e.spellings, a.spellings)) EXPECT_TRUE(std::ranges::equal(s.docFreq, t.docFreq));
          }
        }
        ASSERT_FALSE(HasFailure());
      }
    }
    reader->filterCache()->validateForTest();
  }
  EXPECT_GT(examined[0], 2 * examined[1]);
}

// How much of a split is read does not depend on what has been counted for the words before it:
// if the query cache has those, nothing is counted for them.
TEST_F(TypoToleranceTest, sampledSplitBesideKeptWord) {
  docs.resize(6000);
  for (size_t i = 0; i < docs.size(); i++) {
    Oracle::Value body{{i % 2 ? "green" : "blue", 0}};
    if (i % 2 && rng() % 2) body.push_back({"blue", 1});
    for (int32_t at = 2; at < 10; at++) body.push_back({"red", at});
    if (i < 5) body.push_back({"sume", 10});
    docs[i].fields["body_w"] = {body};
    if (i % 15 == 0) docs[i].fields["title_w"] = {{{"sumegreenblue", 0}}};
    docs[i].deleted = i % 60 == 0 || i % 15 == 1;
  }
  indexDocs(docs.size());
  setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
  std::vector<TypedWords::Place> places(2);
  std::vector<TypedWords::Field> fields{{.name = "body_w"}, {.name = "title_w", .group = 1}};
  int64_t examined = 0;
  auto split = [&](std::string_view second, bool kept) {
    std::vector<TypedWords::Word> words{{.form = "sume", .first = 0}, {.form = second, .first = 1},
                                        {.form = "sumegreenblue", .group = 1, .first = 0, .places = 2}};
    MemPool pool;
    auto uses = kept ? nullptr : std::make_shared<FilterCache::UseRegistry>((FilterCache*)nullptr, *reader);
    Query::Context context(pool, *reader, nullptr, nullptr, {}, uses);
    SkipStatsScope stats;
    // To correct sume it is counted whether that and the longer word are in at most 352 documents.
    const TypedWords typed{places, fields, words, {.common = 17, .splitCount = 5000, .splitSample = 2048}};
    const auto& chosen = Spellings::choose(context, typed);
    examined = SkipStats::typoTermsExamined;
    std::vector<int64_t> docFreq;
    for (const auto& edge : chosen.edges) {
      if (edge.first != 1) continue;
      auto found = std::ranges::find(edge.spellings, Spelling::Kind::SPLIT, &Spelling::kind);
      if (found != edge.spellings.end()) docFreq.assign_range(found->docFreq);
    }
    return docFreq;
  };
  const auto expected = split("greenblue", false);
  const int64_t all = examined;
  ASSERT_FALSE(expected.empty());
  EXPECT_GT(expected[0], 1000);
  split("other", true);
  EXPECT_EQ(expected, split("greenblue", true));
  EXPECT_LT(examined, all);
}

// What is similar to an unfinished word as a whole is found by the search for how terms begin.
TEST_F(TypoToleranceTest, oneSearchForAnUnfinishedWord) {
  for (auto term : {"summer", "summers", "summery", "summerhouse", "sommerhouse", "sumner", "simmer", "sum", "winter", "red"}) {
    docs.push_back({.fields = {{"body_w", {{{term, 0}}}}}});
  }
  indexDocs(docs.size());
  struct Count final : ScanAllowance {
    int64_t terms = 0;
    int64_t charge(int64_t visited) override {
      terms += visited;
      return std::numeric_limits<int64_t>::max();
    }
  };
  for (const char* typed : {"sumer", "summe"}) {
    SCOPED_TRACE(typed);
    Oracle::Query q{.places = {{typed, 0}}, .fields = {{.name = "body_w"}}, .lengths = std::pair(5, 9)};
    q.places[0].unfinished = true;
    Typed words(q, rules());
    SkipStatsScope stats;
    SpellingSteps steps(*reader);
    for (int step = 0; step < 2; step++) steps.next(words.words);
    MemPool pool;
    Query::Context context(pool, *reader);
    auto& segment = reader->segments()[0];
    TermsEnum terms(pool, segment.postingsReader(), *context.getCachedFieldInfo("body_w")->segInfos.at(segment));
    Count once;
    visitSimilar(pool, terms, nullptr, SimilarPattern(typed, 1, true), &once, [](const SimilarRange&) {});
    EXPECT_EQ(once.terms, SkipStats::typoTermsExamined);
  }
}

TEST_F(TypoToleranceTest, sharedSpellingAllowance) {
  for (auto term : {"summer", "summers", "summer's", "summery", "winters", "wintery", "red"}) {
    docs.push_back({.fields = {{"body_w", {{{term, 0}}}}}});
  }
  indexDocs(docs.size());
  int64_t firstCost = 0;
  for (int limitedStep : {0, 1, 2}) {
    SCOPED_TRACE(limitedStep);
    Oracle::Query q{.places = {{limitedStep == 1 ? "red" : "summer", 0}, {"winter", 1}, {"red", 2}},
                    .fields = {{.name = "body_w"}}, .lengths = std::pair(5, 9)};
    Typed typed(q, rules());
    const int64_t limit = limitedStep == 1 ? 1 : limitedStep == 2 ? firstCost : 0;
    SkipStatsScope stats;
    SpellingSteps shared(*reader, limit), fresh(*reader, limit);
    int64_t examined = SkipStats::typoTermsExamined;
    const auto& first = shared.next(typed.words);
    if (limitedStep == 0) {
      firstCost = SkipStats::typoTermsExamined - examined;
      ASSERT_GT(firstCost, 1);
    }
    expectSame(*reader, typed.words, fresh.next(typed.words, false), first);
    EXPECT_EQ((size_t)(limitedStep == 1), shared.warnings.all.size());
    examined = shared.budget.termsExamined();
    const auto& second = shared.next(typed.words);
    if (limitedStep != 2) expectSame(*reader, typed.words, fresh.next(typed.words, false), second);
    EXPECT_EQ(limitedStep == 2, shared.budget.termsExamined() > examined);
    if (limitedStep == 0) {
      expectSame(Oracle(docs, q, rules()), q.places.size(), second);
    } else {
      ASSERT_EQ(1u, shared.warnings.all.size());
      EXPECT_EQ("typo_tolerance_limited", shared.warnings.all[0].code);
      EXPECT_EQ(0, second.edges[limitedStep == 1 ? 1 : 0].candidates);
      if (limitedStep == 2) {
        EXPECT_GT(first.edges[1].candidates, 0);
        expectSame(Oracle(docs, q, rules()).word(1), second.edges[1], Reading::CORRECTED);
        EXPECT_EQ(first.edges[1].correctionDocFreq.data(), second.edges[1].correctionDocFreq.data());
        EXPECT_TRUE(shared.warnings.all[0].message.starts_with("'summer'"));
      }
    }
    examined = shared.budget.termsExamined();
    EXPECT_EQ(&second, &shared.next(typed.words));
    EXPECT_EQ(examined, shared.budget.termsExamined());
    EXPECT_EQ((size_t)(limitedStep != 0), shared.warnings.all.size());
  }
}

// Steps that share a choice give up a word once: what is nowhere in the first one, and
// the others when they are first corrected. Also if it is typed twice.
TEST_F(TypoToleranceTest, wordsThatStepsGiveUp) {
  for (auto term : {"summer", "summers", "winters"}) docs.push_back({.fields = {{"body_w", {{{term, 0}}}}}});
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"summer", 0}, {"winter", 1}, {"summer", 3}, {"winter", 5}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  auto givenUp = [&](bool share) {
    SpellingSteps steps(*reader, 1);
    std::vector<uint64_t> soFar;
    for (uint64_t before = uncorrectedWords; soFar.size() < 3;) {
      steps.next(typed.words, share);
      soFar.push_back(uncorrectedWords - before);
    }
    return soFar;
  };
  EXPECT_EQ((std::vector<uint64_t>{1, 2, 2}), givenUp(true));
  EXPECT_EQ((std::vector<uint64_t>{1, 3, 5}), givenUp(false));
}

// The cut keeps the closest and most frequent of the whole reader. A limit on
// examined terms takes all corrections of a word or none, and says so.
TEST_F(TypoToleranceTest, manyCorrections) {
  for (int i = 0; i < 240; i++) {
    std::string word = "abcdef";
    word[(size_t)i % 5] = (char)('g' + i / 5 % 16);
    if (i % 3 == 0) word += i % 2 ? "-" : "x";
    docs.push_back({.fields = {{"body_w", {{{word, 0}}}}}});
  }
  indexDocs(100);

  Oracle::Query q{.places = {{"abcdef", 0}, {"abc", 1}, {"def", 2}, {"abcdefgh", 4}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  for (int64_t limit : {0, 1 << 20, 40}) {
    MemPool pool;
    std::vector<api::Warning> warnings;
    MultiTermBudget budget({.maxTermsExamined = limit});
    Query::Context context(pool, *reader, &budget, &warnings);
    const Spellings& spellings = Spellings::choose(context, typed.words);
    if (limit != 40) {
      expectSame(Oracle(docs, q, rules()), 4, spellings);
      EXPECT_GT(spellings.edges[0].candidates, 64);
      EXPECT_EQ(64u + 1u, spellings.edges[0].spellings.size());
      EXPECT_TRUE(warnings.empty());
      continue;
    }
    for (const auto& edge : spellings.edges) {
      EXPECT_EQ(0, edge.candidates);
      EXPECT_EQ(1u, edge.spellings.size());
    }
    ASSERT_EQ(2u, warnings.size());  // the short words have no corrections to look for
    EXPECT_EQ("typo_tolerance_limited", warnings[0].code);
  }

  // What is enough for a word is enough if it is typed again.
  SkipStatsScope stats;
  int64_t enough = 0;
  for (size_t times : {1, 2}) {
    q.places.assign(times, {"abcdef", 0});
    Typed repeated(q, rules());
    MemPool pool;
    std::vector<api::Warning> warnings;
    MultiTermBudget budget({.maxTermsExamined = enough});
    Query::Context context(pool, *reader, &budget, &warnings);
    expectSame(Oracle(docs, q, rules()), times, Spellings::choose(context, repeated.words));
    EXPECT_TRUE(warnings.empty());
    enough = SkipStats::typoTermsExamined;
  }
}

// Fields with different forms of a word find spellings among their own terms,
// but share the facts about the word.
TEST_F(TypoToleranceTest, fieldsWithOtherForms) {
  indexTitlesAndBodies();
  auto spell = [&](std::vector<TypedWords::Word> words) {
    std::vector<TypedWords::Place> places(2);
    std::vector<TypedWords::Field> fields{{"title_w", 1.0f, 0}, {"body_w", 1.0f, 1}};
    MemPool pool;
    Query::Context context(pool, *reader);
    TypedWords typed{places, fields, words};
    const Spellings& spellings = Spellings::choose(context, typed);
    std::string out;
    for (const auto& edge : spellings.edges) {
      out += std::format("[{} {}: {}", edge.first, edge.places, writtenCount(edge));
      for (const Spelling& s : edge.spellings) {
        out += std::format(" {}/{}x{}*{}", s.term, s.group, edge.scoredDocFreq(s, (size_t)s.group), s.discount);
        if (s.allowedIn(Reading::TYPED)) out += "!";
      }
      out += "]";
    }
    return out;
  };
  // The word is in one field, so nothing replaces it for free in the other one.
  EXPECT_EQ("[0 1: 1 summer/0x0*1! sumer/0x2*1 summers/1x1*1! summer's/1x1*1 sumers/1x1*1]"
            "[1 1: 1 winter/0x1*1! winters/1x1*1!]"
            "[0 2: 1 summerswinter/0x1*1 summerswinters/1x0*1 summers-winters/1x1*1]",
            spell({{"summer", 0, 0}, {"winter", 0, 1}, {"summers", 1, 0}, {"winters", 1, 1},
                   {"summerswinter", 0, 0, 2, Kind::JOIN, 7}, {"summerswinters", 1, 0, 2, Kind::JOIN, 7}}));
  // The second group drops the first word, and has no form for both together.
  EXPECT_EQ("[0 1: 0 summr/0x0*1! sumer/0x2*1! sumr/0x2*1!]"
            "[1 1: 1 wintr/0x0*1! winter/0x1*1 winters/1x1*1!]"
            "[0 2: 0 summrwintr/0x0*1]",
            spell({{"summr", 0, 0}, {"wintr", 0, 1}, {"winters", 1, 1}, {"summrwintr", 0, 0, 2, Kind::JOIN}}));
}

namespace {

// What a visitor of the query sees.
std::string visited(const TypoQuery& query, Query::Context& context) {
  struct : QueryVisitor {
    std::string seen;
    void term(std::string_view field, std::string_view text, float boost) override {
      seen += std::format("{}:{}*{} ", field, text, boost);
    }
    void phrase(std::string_view field, std::span<const std::span<const std::string_view>> slots,
                std::span<const int32_t>, int32_t, float boost) override {
      seen += std::format("{}:{}+{}*{} ", field, slots[0][0], slots[1][0], boost);
    }
  } visitor;
  query.visit(visitor, context);
  return visitor.seen;
}

} // namespace

// Only positions tell that two words are neighbors.
TEST_F(TypoToleranceTest, twoWordsForOne) {
  SchemaBuilder schema;
  schema.field("body_w").parent = "_w";
  auto& plain = schema.field("plain");
  plain.parent = "_w";
  plain.index_options = api::FieldDef::IndexOptions::DOCS;
  schema.set(helper.collection());
  for (auto [body, other] : {std::pair("new york", "new york"), {"york new", "newyork"}, {"newy ork", "new york"}}) {
    ASSERT_TRUE(helper.index(flatdoc("body_w", body, "plain", other), UpdateMessage::COMMIT).success);
  }
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Field> fields{{"body_w"}, {"plain"}};
  std::vector<TypedWords::Word> words{{"newyork"}};
  TypoQuery query({places, fields, words}, 0.0f, 0);
  MemPool pool;
  Query::Context context(pool, *reader);
  EXPECT_EQ("plain:newyork*1 body_w:new+york*1 ", visited(query, context));
}

namespace {

// The rule for splits, from the texts of all documents by field.
struct SplitReference {
  static constexpr int64_t BLOCK = 128;
  static constexpr int64_t FEW = 16;

  struct Sample {
    int64_t docs = 0;  // with the rarer half
    int64_t read = 0;
    int64_t found = 0;
    bool judged = true;  // chance does not explain it, whatever the last round has besides

    int64_t least() const { return judged ? found : 0; }
    int64_t most() const { return found + docs - read; }
    int64_t estimate() const { return found == 0 ? 0 : (int64_t)((double)found * (double)docs / (double)read); }
  };

  // Up to 128 documents of a segment that have the rarer half: whether they have both as neighbors.
  using Block = std::vector<bool>;

  struct Halves {
    std::vector<Block> blocks;
    double byChance = 0;  // documents with the halves as neighbors
  };

  // By field: what each round has seen.
  using Rounds = std::vector<std::array<Sample, 3>>;

  std::string first, second;  // empty if there is no split
  Rounds rounds;
  bool certain = false;       // at the latest from the last round
  int refused = 0;            // splits of a field that chance explains
  int unjudged = 0;           // that the first round could not tell
  std::vector<Sample> known;  // by field, from the last round that was needed

  static std::vector<std::string> wordsOf(const std::string& text) {
    std::vector<std::string> words;
    for (auto word : std::views::split(text, ' ')) {
      if (!word.empty()) words.emplace_back(word.begin(), word.end());
    }
    return words;
  }

  static Halves halvesOf(const std::vector<std::string>& texts, IndexReader& reader,
                         const std::string& first, const std::string& second) {
    Halves halves;
    size_t base = 0;
    double all = 0, firsts = 0, seconds = 0, firstDocs = 0, secondDocs = 0;
    for (const auto& segment : reader.segments()) {
      Block hasFirst, hasSecond;  // the documents with each half: whether as neighbors
      for (size_t doc = base; doc < base + (size_t)segment.maxDoc(); doc++) {
        auto words = wordsOf(texts[doc]);
        bool neighbors = std::ranges::adjacent_find(words, [&](const auto& a, const auto& b) {
          return a == first && b == second;
        }) != words.end();
        all += (double)words.size();
        firsts += (double)std::ranges::count(words, first);
        seconds += (double)std::ranges::count(words, second);
        if (std::ranges::contains(words, first)) hasFirst.push_back(neighbors);
        if (std::ranges::contains(words, second)) hasSecond.push_back(neighbors);
      }
      base += (size_t)segment.maxDoc();
      const Block& rarer = hasFirst.size() <= hasSecond.size() ? hasFirst : hasSecond;
      for (size_t at = 0; at < rarer.size(); at += BLOCK) {
        halves.blocks.emplace_back(rarer.begin() + (int64_t)at, rarer.begin() + (int64_t)std::min<size_t>(at + BLOCK, rarer.size()));
      }
      firstDocs += (double)hasFirst.size();
      secondDocs += (double)hasSecond.size();
    }
    double rare = std::min(firstDocs, secondDocs);
    if (rare > 0) halves.byChance = -rare * std::expm1(-firsts * seconds / all * (all - (double)base) / all / rare);
    return halves;
  }

  static Sample take(const std::vector<Block>& blocks, int64_t parts) {
    Sample sample;
    for (const Block& block : blocks) sample.docs += (int64_t)block.size();
    auto read = [&](const Block& block) {
      sample.read += (int64_t)block.size();
      sample.found += std::ranges::count(block, true);
    };
    if (sample.docs <= parts * BLOCK) std::ranges::for_each(blocks, read);
    else for (int64_t i = 0; i < parts; i++) read(blocks[(blocks.size() * (size_t)(3 * i + 1)) / (size_t)(3 * parts)]);
    return sample;
  }

  static bool tooFew(const Sample& sample, double byChance) { return std::sqrt((double)sample.found + 1) + 3 < std::sqrt(byChance); }

  std::array<Sample, 3> take(const Halves& halves, int64_t parts, bool proven) {
    std::array rounds{take(halves.blocks, parts), take(halves.blocks, 4 * parts), take(halves.blocks, 16 * parts)};
    const Sample last = rounds[2];
    if (!proven || last.docs == 0) return rounds;
    double most = halves.byChance * std::min(1.0, (double)(16 * parts * BLOCK) / (double)last.docs);
    bool refuse = tooFew(last, halves.byChance * (double)last.read / (double)last.docs);
    refused += refuse;
    unjudged += !refuse && tooFew(rounds[0], most);
    for (Sample& round : rounds) {
      bool ends = round.read == last.read;
      if (refuse && ends) round = {};
      else round.judged = ends || !tooFew(round, most);
    }
    return rounds;
  }

  static int64_t largest(const Rounds& rounds, int round, auto of) {
    int64_t largest = 0;
    for (const auto& field : rounds) largest = std::max(largest, std::invoke(of, field[(size_t)round]));
    return largest;
  }

  SplitReference(const std::vector<std::vector<std::string>>& fields, IndexReader& reader,
                 const std::string& word, int64_t parts) {
    int64_t present = 0;
    for (const auto& texts : fields) {
      present = std::max<int64_t>(present, std::ranges::count_if(texts, [&](const auto& text) {
        return std::ranges::contains(wordsOf(text), word);
      }));
    }
    bool proven = present > 0;
    present = std::max<int64_t>(present, 1);
    std::vector<Rounds> splits;
    size_t best = 0;
    int64_t bestCount = present - 1;
    for (size_t at = 1; at < word.size(); at++) {
      Rounds& split = splits.emplace_back();
      for (const auto& texts : fields) {
        split.push_back(take(halvesOf(texts, reader, word.substr(0, at), word.substr(at)), parts, proven));
      }
      // Only the last estimates count: what is certain before never disagrees with them.
      int64_t count = largest(split, 2, &Sample::estimate);
      if (count > bestCount) {
        best = at;
        bestCount = count;
      }
    }
    if (best == 0) return;
    first = word.substr(0, best);
    second = word.substr(best);
    rounds = splits[best - 1];
    for (const auto& field : rounds) known.push_back(field[2]);
    for (int round = 2; round >= 0; round--) {
      int64_t least = largest(rounds, round, &Sample::least);
      bool decided = least >= present;
      for (size_t at = 1; at < word.size(); at++) {
        if (at != best) decided = decided && largest(splits[at - 1], round, &Sample::most) < least + (at > best);
      }
      if (!decided) break;
      certain = true;
      for (size_t f = 0; f < known.size(); f++) {
        bool all = known[f].read == known[f].docs;
        if (!all && rounds[f][(size_t)round].least() >= FEW) known[f] = rounds[f][(size_t)round];
      }
    }
  }
};

} // namespace

// Splits are chosen from samples of the documents that have both words, and as
// if all were counted where there are no more than the samples hold.
TEST_F(TypoToleranceTest, splitsFromSamples) {
  size_t splits = 0, guessed = 0, refused = 0, unjudged = 0;
  for (int round = 0; round < 5; round++) {
    std::string word;
    for (int i = 0; i < 6; i++) word += "abc"[rng() % 3];
    auto half = [&](size_t at, bool second) { return second ? word.substr(at) : word.substr(0, at); };
    // Two of the splits are about as frequent, and their halves are common. The
    // titles have those mostly the wrong way round.
    size_t frequent[] = {1 + rng() % 5, 1 + rng() % 5};
    std::vector<std::pair<std::string, std::string>> texts(4000);
    for (auto& [body, title] : texts) {
      for (size_t n = 3 + rng() % 4; n > 0; n--) {
        size_t at = frequent[rng() % 2];
        if (rng() % 8 == 0) body += half(at, false) + " " + half(at, true) + " ";
        else body += (rng() % 40 == 0 ? word : half(rng() % 2 == 0 ? at : 1 + rng() % 5, rng() % 2 != 0)) + " ";
      }
      size_t at = frequent[rng() % 4 == 0];
      bool right = rng() % 1000 == 0;
      title = half(at, !right) + " " + half(at, right);
    }
    if (round % 2 != 0) std::ranges::sort(texts);
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100);
    std::vector<Doc> segment;
    std::vector<std::vector<std::string>> byField(2);
    for (const auto& text : texts) {
      const auto& [body, title] = text;
      byField[0].push_back(body);
      byField[1].push_back(title);
      segment.push_back(flatdoc("body_w", body, "title_w", title));
      if (&text != &texts.back() && rng() % (round < 2 ? 100000 : 700) != 0) continue;
      ASSERT_TRUE(helper.indexAll(segment, UpdateMessage::COMMIT).success);
      segment.clear();
    }
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    std::vector<TypedWords::Place> places(1);
    std::vector<TypedWords::Field> fields{{"body_w"}, {"title_w"}};
    std::vector<TypedWords::Word> words{{word}};
    for (int64_t parts : {1, 2, 3, 100}) {
      SplitReference expected(byField, *reader, word, parts);
      refused += (size_t)expected.refused;
      unjudged += (size_t)expected.unjudged;
      SCOPED_TRACE(std::format("{} as {} {}, {} segments, {} parts", word, expected.first, expected.second,
                               reader->segments().size(), parts));
      MemPool pool;
      Query::Context context(pool, *reader);
      auto edge = Spellings::choose(context, {places, fields, words, {.splitCount = 5000, .splitSample = parts * 2048}}).edges[0];
      auto split = std::ranges::find(edge.spellings, Spelling::Kind::SPLIT, &Spelling::kind);
      ASSERT_EQ(expected.first.empty(), split == edge.spellings.end());
      if (expected.first.empty()) continue;
      splits++;
      guessed += !expected.certain;
      EXPECT_EQ(expected.first, split->term);
      EXPECT_EQ(expected.second, split->second);
      int64_t count = 0;
      for (size_t f = 0; f < fields.size(); f++) {
        SCOPED_TRACE(fields[f].name);
        const auto& known = expected.known[f];
        EXPECT_EQ(known.found > 0 ? Spelling::Presence::SEEN : known.most() > 0 ? Spelling::Presence::UNSEEN
                                                                                : Spelling::Presence::ABSENT,
                  split->in(f));
        EXPECT_EQ(known.estimate(), split->docFreq[f]);
        EXPECT_EQ(known.found == 0 && known.most() > 0 ? 1 : known.estimate(), edge.scoredDocFreq(*split, f));
        count = std::max(count, known.estimate());
      }
      EXPECT_EQ(count, split->count);
    }
  }
  EXPECT_GT(splits, 5u);
  EXPECT_GT(guessed, 0u);
  EXPECT_GT(refused, 0u);
  EXPECT_GT(unjudged, 0u);
}

// Strewn at random the halves would be next to each other in 323 documents. 224
// may be that few by accident, 223 not. The expectation uses all documents.
TEST_F(TypoToleranceTest, splitsThatChanceExplains) {
  struct Case { int segments, pairs; bool isSplit; };
  for (auto [segments, pairs, isSplit] : {Case{1, 223, false}, {1, 224, true}, {3, 180, false}, {3, 270, true}}) {
    for (bool somewhere : {true, false}) {
      SCOPED_TRACE(std::format("{} pairs, {} segments, the word is there: {}", pairs, segments, somewhere));
      std::vector<Doc> bodies;
      for (int i = 0; i < 800 + pairs; i++) {
        bodies.push_back(flatdoc("body_w", i < 400 ? "ab ab ab" : i < 800 ? "cd cd cd" : "ab cd"));
      }
      bodies.push_back(flatdoc("body_w", somewhere ? "abcd" : "other"));
      std::ranges::shuffle(bodies, rng);
      helper.clear();
      helper.getIndexWriter()->setMergeFactor(100);
      for (int i = 0; i < segments; i++) {
        auto from = bodies.begin() + bodies.size() * i / segments, to = bodies.begin() + bodies.size() * (i + 1) / segments;
        ASSERT_TRUE(helper.indexAll({from, to}, UpdateMessage::COMMIT).success);
      }
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      EXPECT_EQ(isSplit || !somewhere ? "ab cd" : "", splitOf("abcd"));
    }
  }
}

// The smallest sample has enough documents with the two to count them, and too few to see
// that chance would give more.
TEST_F(TypoToleranceTest, splitsThatOnlyTheLargestSampleRefuses) {
  std::vector<Doc> bodies{flatdoc("body_w", "abcd")};
  for (int i = 0; i < 3000; i++) bodies.push_back(flatdoc("body_w", i % 5 ? "cd cd cd cd ab ab ab ab" : "cd cd cd ab cd ab ab ab"));
  ASSERT_TRUE(helper.indexAll(bodies, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ("", splitOf("abcd", 2048));
}

// Chance uses the field totals even when the halves mostly occur in different segments.
TEST_F(TypoToleranceTest, splitsOfUnlikeSegments) {
  for (int segments : {1, 2}) {
    std::vector<Doc> bodies[2];
    for (int half : {0, 1}) {
      auto& to = bodies[segments == 1 ? 0 : half];
      for (int i = 0; i < 3000; i++) to.push_back(flatdoc("body_w", half ? "other base" : "data other"));
      for (int i = 0; i < 10; i++) to.push_back(flatdoc("body_w", "data base"));
      to.push_back(flatdoc("body_w", "database"));
    }
    for (int i = 0; i < segments; i++) ASSERT_TRUE(helper.indexAll(bodies[i], UpdateMessage::COMMIT).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ("", splitOf("database"));
    helper.clear();
  }
}

TEST_F(TypoToleranceTest, commonSplitsThatFitUseExactCounts) {
  constexpr int64_t sample = 16 * Postings::DOCS_BLOCK_SIZE;
  for (bool reverse : {false, true}) {
    for (int known : {1, 2}) {
      docs.assign((size_t)sample, {});
      for (int i = 0; i < sample; ++i) {
        bool first = i < sample / 2;
        auto& text = docs[(size_t)i].fields["body_w"].emplace_back();
        text = first != reverse && i % (sample / 2) < 1000 ? asAn : anAs;
        if (first == reverse && i % (sample / 2) < known) text.push_back({"asan", 2});
      }
      indexUncached((size_t)sample / 2);
      EXPECT_EQ(known == 1 ? "as an" : "", splitOf("asan", sample, 1000)) << reverse;
    }
  }
}

TEST_F(TypoToleranceTest, commonSplitStopsAtTheFirstSampleWithMatches) {
  constexpr int32_t block = Postings::DOCS_BLOCK_SIZE;
  constexpr int32_t blocks = 64;
  for (bool firstHasMatches : {true, false}) {
    docs.assign(blocks * block, {});
    for (int i = 0; i < blocks * block; ++i) {
      bool adjacent = i % 4 == 0 && (firstHasMatches || i / block != blocks / 3);
      auto& text = docs[(size_t)i].fields["body_w"].emplace_back();
      text = adjacent ? asAn : anAs;
      if (i < 6) text.push_back({"asan", 2});
      if (i < 64) {
        text.push_back({"asa", 3});
        text.push_back({"n", 4});
      }
    }
    indexUncached(docs.size());
    SkipStatsScope stats;
    EXPECT_EQ("", splitOf("asan", 16 * block, 1000));
    if (firstHasMatches) {
      EXPECT_EQ(block, SkipStats::typoPairSampleDocs);
    } else {
      EXPECT_GT(SkipStats::typoPairSampleDocs, block);
    }
  }
}

// Both halves are common in the bodies only. The title keeps the split if the bodies have it as often as
// the word, and not less often than by chance, which the first sample is too small to say.
TEST_F(TypoToleranceTest, commonSplitFromSamplesInAnotherField) {
  constexpr int32_t block = Postings::DOCS_BLOCK_SIZE;
  const Oracle::Value oldMan{{"old", 0}, {"man", 1}}, manOld{{"man", 0}, {"old", 1}}, old{{"old", 0}}, man{{"man", 0}};
  for (auto [every, isSplit] : {std::pair{16, false}, {4, true}}) {
    docs.assign(64 * block, {});
    for (int i = 0; i < 64 * block; ++i) {
      auto& doc = docs[(size_t)i];
      auto& body = doc.fields["body_w"].emplace_back(i % every ? manOld : oldMan);
      if (i < 6) body.push_back({"oldman", 2});
      // Its one pair is in the second of 32 blocks, which no sample reads.
      doc.fields["title_w"] = {i == 3 * block ? oldMan : i % 2 ? man : old};
    }
    indexUncached(docs.size());
    EXPECT_EQ(isSplit ? "old man" : "", splitOf("oldman", 16 * block, 5000, {{"body_w"}, {"title_w"}}));
    EXPECT_EQ("", splitOf("oldman", 16 * block, 5000));
  }
}

// The first sample of the titles is the one block without the pair. The larger ones prove the split for all
// fields, but not that the bodies have it more often than by chance.
TEST_F(TypoToleranceTest, commonSplitProvenAfterTheFirstSample) {
  constexpr int32_t block = Postings::DOCS_BLOCK_SIZE;
  docs.assign(64 * block, {});
  for (int i = 0; i < 64 * block; ++i) {
    auto& doc = docs[(size_t)i];
    auto& body = doc.fields["body_w"].emplace_back(i % 16 ? anAs : asAn);
    if (i < 3) body.push_back({"asan", 2});
    if (i < 32 * block) doc.fields["title_w"] = {i / block == 10 ? anAs : asAn};
  }
  indexUncached(docs.size());
  std::vector<int64_t> docFreq;
  EXPECT_EQ("as an", splitOf("asan", 16 * block, 5000, {{"body_w"}, {"title_w"}}, &docFreq));
  ASSERT_EQ(2u, docFreq.size());
  EXPECT_EQ(0, docFreq[0]);
  EXPECT_GT(docFreq[1], 3000);
}

TEST_F(TypoToleranceTest, repartitioningCanChangeASplitSample) {
  constexpr int32_t block = Postings::DOCS_BLOCK_SIZE;
  std::vector<Doc> docs;
  for (int i = 0; i < 32 * block; ++i) {
    bool adjacent = i >= 10 * block && i < 10 * block + block / 2;
    docs.push_back(flatdoc("body_w", adjacent ? "alpha beta" : "alpha other beta"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ("alpha beta", splitOf("alphabeta", 16 * block));

  helper.clear();
  ASSERT_TRUE(helper.indexAll(std::span(docs).first(block / 2), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(std::span(docs).subspan(block / 2), UpdateMessage::COMMIT).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  EXPECT_EQ("", splitOf("alphabeta", 16 * block));
}

// The title has as many words that begin with "ran" as the largest sample has documents, so all of them
// are read, wherever they are. The body has one more: there a sample decides. The first one is block 21.
TEST_F(TypoToleranceTest, begunSplitsOfFewCompletionsNeedNoSample) {
  constexpr int block = Postings::DOCS_BLOCK_SIZE;
  // By chance 408 documents would have the pair. 295 may be that few by accident, 294 not.
  for (int pairs : {100, 294, 295, 380}) {
    for (int from : {21, 22}) {
      SCOPED_TRACE(std::format("{} pairs from block {}", pairs, from));
      std::vector<Doc> texts;
      for (int i = 0; i < 64 * block; i++) {
        bool pair = i >= from * block && i < from * block + pairs;
        std::string title = pair ? "the ranch of" : i < 16 * block - pairs ? "ranger the of" : "the other of";
        texts.push_back(flatdoc("title_w", title, "body_w", i == 64 * block - 1 ? "ranger the of" : title));
      }
      texts.push_back(flatdoc("title_w", "theran", "body_w", "theran"));
      helper.clear();
      ASSERT_TRUE(helper.indexAll(texts, UpdateMessage::COMMIT).success);
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      using Counts = std::vector<int64_t>;
      const int title = pairs < 295 ? 0 : pairs;
      EXPECT_EQ(title == 0 ? Counts{} : Counts{title}, begunSplitOf("theran", {{.name = "title_w"}}).second);
      // The sample of the body is block 21. If that has pairs, they seem to be in as many documents as have a
      // completion. It is too small to see that chance would give more.
      const int body = from == 21 ? 16 * block + 1 : 0;
      EXPECT_EQ(title + body == 0 ? Counts{} : (Counts{title, body}),
                begunSplitOf("theran", {{.name = "title_w"}, {.name = "body_w"}}).second);
    }
  }
}

// All documents with "ranch" are read. Those with "angle" are more, so of "ther" it is one block in four.
TEST_F(TypoToleranceTest, begunSplitReadWholeAgainstOneSampled) {
  constexpr int block = Postings::DOCS_BLOCK_SIZE;
  for (int every : {8, 2}) {
    std::vector<Doc> texts;
    for (int i = 0; i < 64 * block; i++) {
      std::string title = i % 4 ? "the of" : "the ranch";
      title += i % every == 0 ? " ther angle" : i % 2 == 0 ? " angle ther" : " ther of";
      texts.push_back(flatdoc("title_w", title));
    }
    texts.push_back(flatdoc("title_w", "theran"));
    helper.clear();
    ASSERT_TRUE(helper.indexAll(texts, UpdateMessage::COMMIT).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto [first, documents] = begunSplitOf("theran", {{.name = "title_w"}});
    EXPECT_EQ(every == 8 ? "the" : "ther", first);
    EXPECT_EQ((std::vector<int64_t>{every == 8 ? 16 * block : 32 * block}), documents);
  }
}

// The same against the reference, which counts all documents. The pairs are in a part of them, many or
// too few, and some have two completions. If the word is nowhere, one with another letter is in up to 1 of 20.
TEST_F(TypoToleranceTest, begunSplitsAgainstChance) {
  size_t splits = 0, refused = 0, nearest = 0, beside = 0;
  for (int round = 0; round < 32; round++) {
    docs.assign(3000 + rng() % 3000, {});
    const size_t from = rng() % 1500, upTo = from + (round % 2 ? 50 + rng() % 100 : 800 + rng() % 700);
    const bool present = round % 8 > 1;
    const size_t corrected = 20 << round / 8 * 2;
    for (size_t i = 0; i < docs.size(); i++) {
      docs[i].deleted = round % 3 == 0 && rng() % 9 == 0;
      for (auto field : FIELDS) {
        auto& value = docs[i].fields[std::string(field)].emplace_back();
        const auto kind = rng() % 20;
        const std::string end = "cd" + std::string(rng() % 3, 'e');
        if (i >= from && i < upTo && kind < 5) value = {{"ab", 0}, {end, 1}, {kind == 0 ? "cd" : "x", 2}};
        else if (kind < 4) value = {{end, 0}, {"ab", 1}, {"x", 2}};
        else value = {{"ab", 0}, {!present && i % corrected == 0 ? "abzd" : "x", 1}, {present && i % 1000 == 7 ? "abcde" : "y", 2}};
      }
    }
    indexDocs(docs.size() / (1 + rng() % 4) + 1);
    Oracle::Query q{.places = {{.word = "abcd", .unfinished = true}},
                    .fields = {{.name = std::string(FIELDS[0])}, {.name = std::string(FIELDS[1])}}};
    Oracle::Rules often{.splitCount = 5000};
    Oracle oracle(docs, q, often);
    Typed typed(q, often);
    typed.words.rules.splitSample = 16 * Postings::DOCS_BLOCK_SIZE;
    MemPool pool;
    Query::Context context(pool, *reader);
    SCOPED_TRACE(std::format("round {}, pairs from {} to {} of {}", round, from, upTo, docs.size()));
    const auto& reference = oracle.word(0).spellings;
    const auto& spellings = Spellings::choose(context, typed.words).edges.front().spellings;
    auto expected = std::ranges::find_if(reference, [](const Oracle::Spelling& s) { return s.kind == Oracle::Kind::SPLIT && s.beginning; });
    auto split = std::ranges::find(spellings, true, &Spelling::begun);
    ASSERT_EQ(expected == reference.end(), split == spellings.end());
    if (split == spellings.end()) {
      refused++;
      continue;
    }
    splits++;
    EXPECT_EQ(expected->word, split->term);
    EXPECT_EQ(expected->second, split->second);
    EXPECT_EQ(expected->count, split->count);
    EXPECT_EQ((int)expected->from, (int)split->from);
    EXPECT_TRUE(std::ranges::equal(expected->docFreq, split->docFreq));
    auto other = std::ranges::find(reference, std::string("abzd"), &Oracle::Spelling::word);
    auto correction = std::ranges::find(spellings, std::string_view("abzd"), &Spelling::term);
    ASSERT_EQ(other == reference.end(), correction == spellings.end());
    if (correction == spellings.end()) continue;
    EXPECT_EQ(other->discount, correction->discount);
    if (split->count > correction->count) (correction->discount < 1 ? nearest : beside)++;
  }
  EXPECT_GT(splits, 0u);
  EXPECT_GT(refused, 0u);
  EXPECT_GT(nearest, 0u);
  EXPECT_GT(beside, 0u);
}

// The same against the reference, with halves in several fields and few or many
// neighbors among them.
TEST_F(TypoToleranceTest, splitsAgainstChance) {
  size_t kept = 0, partly = 0, none = 0;
  for (int round = 0; round < 40; round++) {
    docs.assign(600 + rng() % 1500, {});
    size_t OF_TWELVE[] = {1, 1, 6, 12, 12};
    size_t allowed[] = {OF_TWELVE[rng() % 5], OF_TWELVE[rng() % 5]};
    if (round == 0) allowed[0] = allowed[1] = 1;  // no split at all is the rarest outcome
    bool alike = rng() % 2;  // or half of the documents have few of the one word, the others few of the other
    for (auto& doc : docs) {
      std::array words{"ab", "cd", "abc", "d"};
      if (!alike && rng() % 20) &doc - docs.data() < std::ssize(docs) / 2 ? words[1] = "ab" : words[0] = "cd";
      for (int f : {0, 1}) {
        auto& value = doc.fields[std::string(FIELDS[(size_t)f])].emplace_back();
        for (size_t n = 1 + rng() % 5; n > 0; n--) {
          std::string word = rng() % 300 == 0 ? "abcd" : words[rng() % 4];
          bool pair = !value.empty() && value.back().text + word == "abcd";
          if (!pair || rng() % 12 < allowed[f]) value.push_back({word, (int32_t)value.size()});
        }
      }
    }
    indexDocs(docs.size() / (1 + rng() % 4) + 1);
    Oracle::Query q{.places = {{"abcd"}}, .fields = {{.name = std::string(FIELDS[0])}, {.name = std::string(FIELDS[1])}}};
    Oracle::Rules often{.splitCount = 5000};
    Oracle oracle(docs, q, often);
    Typed typed(q, often);
    MemPool pool;
    Query::Context context(pool, *reader);
    expectSame(oracle, 1, Spellings::choose(context, typed.words));
    auto split = std::ranges::find(oracle.word(0).spellings, Oracle::Kind::SPLIT, &Oracle::Spelling::kind);
    if (split == oracle.word(0).spellings.end()) none++;
    else std::ranges::contains(split->docFreq, 0) ? partly++ : kept++;
  }
  EXPECT_GT(kept, 0u);
  EXPECT_GT(partly, 0u);
  EXPECT_GT(none, 0u);
}

// Two words that nearly all documents have, but few next to each other. What the
// samples miss is not made up, and not lost either.
TEST_F(TypoToleranceTest, twoCommonWordsForOne) {
  int64_t neighbors = 0;
  for (int n : {9000, 6000}) {
    std::vector<Doc> segment;
    for (int i = 0; i < n; i++) {
      // The first block of the reader has what small samples do not see.
      bool first = n == 9000 && i == 1;
      bool neighbor = !first && rng() % 3 == 0;
      neighbors += neighbor;
      segment.push_back(flatdoc("body_w", std::string(neighbor ? "in the of" : "the in of") + (first ? " in" : "")
                                              + (i % 2500 == 0 ? " the" : ""),
                                "title_w", first ? "in the intbe" : "the in intbe", "other_w", "in intbe"));
    }
    ASSERT_TRUE(helper.indexAll(segment, UpdateMessage::COMMIT).success);
  }
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<TypedWords::Place> places(1);
  struct Found {
    std::vector<Spelling::Presence> in;
    std::vector<int64_t> docFreq;  // to score with
    int64_t docs = 0;
    float first = 0;  // the score of the document with all that is rare
    std::string visited;
    Reading from = Reading::TYPED;

    bool operator==(const Found&) const = default;
  };
  auto find = [&](std::string_view word, int64_t sample, std::vector<TypedWords::Field> fields, bool correct = false) {
    std::vector<TypedWords::Word> words{{.form = word, .noEdit = !correct}};
    TypoQuery query({places, fields, words, {.splitSample = sample}}, 0.0f, 0);
    MemPool pool;
    Query::Context context(pool, *reader);
    query.validateLogical(context.planningContext());
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    Found found;
    for (auto& segment : reader->segments()) {
      auto* scorer = weight->createScorer(pool, segment);
      for (int32_t doc; scorer != nullptr && (doc = scorer->next()) != PostingsReader::END; found.docs++) {
        if (segment.ord == 0 && doc == 1) found.first = scorer->score();
      }
    }
    const auto& edge = query.spellings(context).edges[0];
    for (const Spelling& s : edge.spellings) {
      if (s.kind != Spelling::Kind::SPLIT) continue;
      found.from = s.from;
      for (size_t f = 0; f < fields.size(); f++) {
        found.in.push_back(s.in(f));
        found.docFreq.push_back(edge.scoredDocFreq(s, f));
      }
    }
    found.visited = visited(query, context);
    return found;
  };
  constexpr int64_t SMALL = 2048, LARGE = 8192, ALL = 32768;
  for (int64_t sample : {LARGE, ALL}) {
    SCOPED_TRACE(sample);
    Found inThe = find("inthe", sample, {{"body_w"}});
    EXPECT_EQ(neighbors, inThe.docs);
    EXPECT_NEAR((double)neighbors, (double)inThe.docFreq.at(0), sample == LARGE ? 0.3 * (double)neighbors : 0);
    EXPECT_EQ(inThe, find("inthe", sample, {{"body_w"}}));
  }
  Found ofThe = find("ofthe", ALL, {{"body_w"}});
  EXPECT_EQ(7, ofThe.docFreq.at(0));
  EXPECT_EQ(7, ofThe.docs);

  // A split that was never seen is not taken.
  EXPECT_TRUE(find("ofin", SMALL, {{"body_w"}}).in.empty());
  EXPECT_EQ(1, find("ofin", ALL, {{"body_w"}}).docs);

  // One that is taken is looked for wherever it may be.
  using enum Spelling::Presence;
  std::vector<TypedWords::Field> fields{{"body_w"}, {"title_w", 3.0f}, {"other_w"}};
  Found some = find("inthe", SMALL, fields);
  Found all = find("inthe", ALL, fields);
  EXPECT_EQ((std::vector{SEEN, UNSEEN, ABSENT}), some.in);
  EXPECT_EQ((std::vector{SEEN, SEEN, ABSENT}), all.in);
  EXPECT_EQ(1, some.docFreq[1]);
  EXPECT_EQ(1, all.docFreq[1]);
  EXPECT_EQ(neighbors + 1, some.docs);
  EXPECT_EQ(neighbors + 1, all.docs);
  EXPECT_GT(some.first, 0.0f);
  EXPECT_EQ(some.first, all.first);
  EXPECT_EQ("body_w:in+the*1 title_w:in+the*3 ", some.visited);
  Found paid = find("inthe", SMALL, fields, true);
  EXPECT_EQ(Reading::SPACING, paid.from);
  ASSERT_EQ((std::vector{SEEN, UNSEEN, ABSENT}), paid.in);
  EXPECT_EQ(15000, paid.docFreq[1]);
  EXPECT_EQ(0, paid.docFreq[2]);
}

// Corrections that win by little or lose by little: they are at most as good as
// their highest score, which many of them nearly reach.
TEST_F(TypoToleranceTest, correctionsThatHardlyWin) {
  for (int copies : {1, 3, 60}) {
    for (int length = 0; length < 60; length++) {
      Oracle::Document& doc = docs.emplace_back();
      auto& title = doc.fields["title_w"].emplace_back();
      for (int i = 0; i < copies; i++) title.push_back({"sumer", i});
      auto& body = doc.fields["body_w"].emplace_back();
      body.push_back({"summer", 0});
      for (int i = 0; i < length; i++) body.push_back({"and", i + 1});
    }
  }
  indexDocs(docs.size());
  for (float weight : {2.0f, 3.0f, 4.0f}) {
    for (int32_t minMatch : {0, 1}) {
      SCOPED_TRACE(std::format("weight {} minMatch {}", weight, minMatch));
      Oracle::Query q{.places = {{"summer", 0}}, .fields = {{.name = "title_w", .weight = weight}, {.name = "body_w"}},
                      .minMatch = minMatch};
      if (minMatch > 0) q.places.push_back({"nowhere", 2});
      checkScorers(q);
    }
  }
  EXPECT_GT(corrected, 50u);
  EXPECT_LT(corrected, matched - 100);
}

// Values are found as they are typed. So is a text where the word may not be
// changed. A place is there if any of its words is, also one over its neighbors.
TEST_F(TypoToleranceTest, values) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "summers", "tag_s", "sumers", "body_w", "sumers winters"),
                               flatdoc("id", "sumners", "tag_s", "wint-er", "body_w", "summer's"),
                               flatdoc("id", "3", "tag_s", "summers-winter"),
                               flatdoc("id", "4", "body_w", "amazon.com com amazin")}, UpdateMessage::COMMIT).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<TypedWords::Place> places(2);
  places.front().next = TypedWords::Link::MARK;
  std::vector<TypedWords::Field> fields{{"body_w", 1.0f, 0}, {"tag_s", 1.0f, 1}, {"id", 1.0f, 2}};
  auto spell = [&](std::vector<TypedWords::Word> words) {
    MemPool pool;
    Query::Context context(pool, *reader);
    std::string out;
    for (const auto& edge : Spellings::choose(context, {places, fields, words}).edges) {
      out += std::format("[{}+{}", edge.first, edge.places);
      for (const Spelling& s : edge.spellings) {
        out += std::format(" {}{}", s.term, s.allowedIn(Reading::TYPED) ? "!" : "");
        for (int64_t docFreq : s.docFreq) out += std::format(" {}", docFreq);
      }
      out += "]";
    }
    return out;
  };
  EXPECT_EQ("[0+1 summers! 0 0 0][0+2 summers-winter! 0 1 0]",
            spell({{"summers", 1, 0}, {"summers-winter", 1, 0, 2, Kind::VALUE}}));
  EXPECT_EQ("[0+1 summers! 0 0 0]", spell({{"summers", 0, 0, 1, Kind::VALUE}}));
  // Nowhere in the text, so replaced for free, unless a value has it.
  TypedWords::Word winter{"winter", 0, 1};
  EXPECT_EQ("[1+1 winter! 0 0 0 winters! 1 0 0]", spell({winter}));
  EXPECT_EQ("[1+1 winter! 0 0 0 winters 1 0 0][0+2 summers-winter! 0 1 0]",
            spell({winter, {"summers-winter", 1, 0, 2, Kind::VALUE}}));
  EXPECT_EQ("[0+1 summers! 0 0 0 summer's 1 0 0 sumers 1 0 0 summers! 0 0 1]",
            spell({{"summers", 0, 0}, {"summers", 2, 0, 1, Kind::VALUE}}));

  // One word over a mark is not corrected, but one over a point as if it had one
  // place, also if its parts are somewhere.
  std::vector<TypedWords::Word> parts{{"amazin", 0, 0}, {"com", 0, 1}, {"amazin.com", 0, 0, 2}};
  EXPECT_EQ("[0+1 amazin! 1 0 0][1+1 com! 1 0 0][0+2 amazin.com! 0 0 0]", spell(parts));
  places[0].next = TypedWords::Link::POINT;
  EXPECT_EQ("[0+1 amazin! 1 0 0][1+1 com! 1 0 0][0+2 amazin.com! 0 0 0 amazon.com! 1 0 0]", spell(parts));
}

namespace {

// The steps of a list, as the request keeps them. The root of a later round has only the
// lists that ran again.
const ListStep& stepOf(const LocalReq& req, std::string_view list = "q") {
  auto* root = static_cast<RootOp::Calc*>(req.rootCalc.get());
  while (!root->getOp().subOps.contains(list)) root = static_cast<RootOp::Calc*>(root->earlier.get());
  return *static_cast<TopDocsReq&>(*root->getOp().subOps.at(list)).step;
}

// The match keys of a list are about this query, as they are about an instant_query.
Query* asBox(PluginQueryContext& ctx, Query* query) {
  if (ctx.parse.boxes) ctx.parse.boxes->push_back({.query = query, .instant = true, .required = ctx.steps.required});
  return query;
}

// The query has no form in requests yet, so a test names one by its number. With `below` it
// relaxes.
std::vector<const TypoQuery*> numbered;
[[maybe_unused]] const bool registered = [] {
  QueryRegistry::global().add("numbered_typo", [](PluginQueryContext& ctx) -> Query* {
    const TypoQuery& query = *numbered.at((size_t)ctx.params.requireInt("n"));
    auto below = ctx.params.getInt("threshold");
    TypoQuery::Relax relax;
    if (below) {
      relax.typosBelow = *below;
      relax.missingBelow = *below;
    }
    relax.maxMissing = (int32_t)ctx.params.getInt("max_missing", relax.maxMissing);
    ctx.params.rejectUnknown();
    if (below) {
      return asBox(ctx, TypoSteps::build(ctx.parse, ctx.steps, ctx.name, relax, [&](TypoSteps& steps) {
        int32_t needed = (int32_t)std::ranges::count_if(query.getTyped().places, [](const auto& place) { return place.needed; });
        return steps.add(query.getTyped(), query.getTie(), 0, std::max(needed, 1), query.getLayout(),
                         query.getProximity());
      }));
    }
    int32_t required = query.requiredPlaces();
    int32_t minMatch = required < (int32_t)query.getTyped().places.size() ? required : 0;
    return asBox(ctx, ctx.parse.pool.make<TypoQuery>(query.getTyped(), query.getTie(), minMatch, 0, nullptr,
                                                     query.getLayout(), query.getProximity()));
  });
  // A query around all of them, as `box` has them by numbered_part. In its steps the first
  // one relaxes, and the others allow any correction.
  static std::vector<Query*> parts;
  QueryRegistry::global().add("numbered_part", [](PluginQueryContext& ctx) {
    return parts.at((size_t)ctx.params.requireInt("n"));
  });
  QueryRegistry::global().add("numbered_box", [](PluginQueryContext& ctx) -> Query* {
    int64_t below = ctx.params.requireInt("threshold");
    int32_t missing = (int32_t)ctx.params.getInt("max_missing", TypoQuery::MAX_OMISSIONS);
    return asBox(ctx, ctx.steps.build(ctx.parse, ctx.name, "the last step", [&](ListStep* list) -> StepSlot::Form {
      auto make = [&](size_t n, int32_t step) {
        TypedWords typed = numbered[n]->getTyped();
        if (step == 0) typed.rules.loosest = std::min(typed.rules.loosest, Reading::SPACING);
        return ctx.parse.pool.make<TypoQuery>(typed, numbered[n]->getTie(), 0, n == 0 ? std::min(step, missing) : 0);
      };
      int32_t step = list ? list->step : 2;
      bool last = true;
      parts.clear();
      for (size_t n = 0; n < numbered.size(); n++) {
        parts.push_back(make(n, step));
        last &= parts[n]->equals(*make(n, step + 1));
      }
      auto& words = static_cast<const TypoQuery&>(*parts[0]);
      if (list && words.getOmissions() > 0) list->words = &words;
      return {ctx.requireQuery("box"), {last ? 0 : below}};
    }));
  });
  return true;
}();

std::map<std::string, int64_t> counts(const api::FacetResult& facet) {
  std::map<std::string, int64_t> result;
  auto labels = std::get<api::ColStr>(facet.bucket_ids->kind).v;
  for (size_t i = 0; i < labels.size(); i++) result[std::string(labels[i])] = facet.counts[i];
  return result;
}

Oracle::Count countOf(const api::DocList& list, size_t row) {
  auto get = [&](std::string_view key) {
    return (int32_t)std::get<int64_t>(std::get<api::ColVal>(list.columns.at(key).kind).v[row].kind);
  };
  return {.missing = get("_missing_"), .typos = get("_typos_"), .spacing = get("_spacing_")};
}

std::string describe(const Oracle::Query& q) {
  std::string out = std::format("min_match {} omissions {}:", q.minMatch, q.omissions);
  for (const auto& p : q.places) out += std::format(" {}{}{}", p.needed ? "+" : "", p.word, p.unfinished ? "*" : "");
  for (const auto& field : q.fields) {
    if (!field.complete || !field.typos) out += std::format(" [{} prefix={} typos={}]", field.name, field.complete, field.typos);
    if (field.prefixLengthWeight != 0.5f) out += std::format(" [{} length_weight={}]", field.name, field.prefixLengthWeight);
  }
  return out + std::format(" with factors {} {} {} {}", q.factors.readings[1], q.factors.readings[2], q.factors.lacking[1], q.factors.wholeWord);
}

std::string describe(const Oracle::Match& m) {
  std::string out = std::format("doc {} scores {} and lacks {}:", m.doc, m.score, m.lacks);
  for (const Oracle::Part& p : m.parts) {
    out += std::format(" {}+{} by '{}' in field {}, reading {}: {};", p.unit->place, p.unit->places,
                       p.spellings[p.field]->word, p.field, (int)p.reading, p.score);
  }
  return out;
}

} // namespace

TEST_F(TypoToleranceTest, commonSplitUsesLiveHalvesBeforeAndAfterMerge) {
  docs.resize(8);
  const Oracle::Value joined{{"asan", 0}};
  for (size_t i = 0; i < docs.size(); ++i) {
    docs[i].fields["body_w"] = {i < 2 ? asAn : i < 7 ? anAs : joined};
    docs[i].deleted = i >= 2 && i < 6;
  }
  indexDocs(4);
  Oracle::Query q{.places = {{"asan"}}, .fields = {{"body_w"}}};
  auto ids = [&](int64_t threshold) {
    Oracle::Rules policy{.splitCount = threshold};
    Typed typed(q, policy);
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":{"numbered_typo":{"n":0}},"fields":["id"]})", req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    EXPECT_OK(req);
    auto found = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    std::set<std::string> expected;
    for (const auto& hit : Oracle(docs, q, policy).matches()) expected.insert(std::to_string(hit.doc));
    std::set<std::string> actual(found.begin(), found.end());
    EXPECT_EQ(expected, actual);
    return actual;
  };
  auto kept = ids(3);
  auto refused = ids(2);
  EXPECT_EQ((std::set<std::string>{"0", "1", "7"}), kept);
  EXPECT_EQ((std::set<std::string>{"7"}), refused);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  EXPECT_EQ(4, helper.getIndexWriter()->snapshots.readers.getReader()->maxDoc());
  EXPECT_EQ(kept, ids(3));
  EXPECT_EQ(refused, ids(2));
}

// With a floor, that of a document or one that rises, no document that has it is
// missing or scored differently, asked for in blocks and one by one.
void TypoToleranceTest::checkFloors(Query::Weight& weight, IndexReader::Segment& segment,
                                    const std::vector<int32_t>& docs, const std::vector<float>& scores) {
  std::mt19937 rng((uint32_t)this->rng());
  if (docs.empty()) return;
  int32_t maxDoc = segment.maxDoc();
  auto sorted = scores;
  std::ranges::sort(sorted, std::greater<>());
  std::vector<int32_t> found((size_t)maxDoc);
  std::vector<float> given((size_t)maxDoc);
  for (int n = 0; n < 12; n++) {
    MemPool pool;
    auto* scorer = weight.createScorer(pool, segment);
    size_t m = 0;
    float floor = std::numeric_limits<float>::lowest();
    auto raise = [&] {
      // The highest ones let most be passed over.
      size_t rank = rng() % 2 ? rng() % std::min<size_t>(sorted.size(), 20) : rng() % sorted.size();
      float next = sorted[rank];
      if (n % 3 != 0) {
        next = std::nextafter(next, n % 3 == 1 ? -INFINITY : INFINITY);
      }
      floor = std::max(floor, next);
      scorer->setMinCompetitiveScore(floor);
    };
    // The ones before doc that were not returned.
    auto passOver = [&](int32_t doc) {
      for (; m < docs.size() && docs[m] < doc; m++) ASSERT_LT(scores[m], floor) << docs[m];
    };
    auto check = [&](int32_t doc, float score) {
      passOver(doc);
      ASSERT_TRUE(m < docs.size() && docs[m] == doc) << doc;
      if (scores[m] >= floor) {
        ASSERT_EQ(std::bit_cast<uint32_t>(scores[m]), std::bit_cast<uint32_t>(score)) << doc;
      } else {
        ASSERT_LT(score, floor) << doc;
      }
      m++;
    };
    if (n % 2 == 0) raise();
    int32_t changeAt = (int32_t)(rng() % (uint32_t)maxDoc);
    if (n < 4) {
      for (int32_t upTo = 0, resume = 0; upTo < maxDoc; resume = upTo) {
        upTo = rng() % 4 ? std::min(maxDoc, upTo + 1 + (int32_t)(rng() % 6000)) : maxDoc;
        for (int32_t count = 1, size = 1; size == count;) {
          count = 1 + (int32_t)(rng() % 300);
          size = scorer->fillScoreBlock(found.data(), given.data(), count, upTo);
          for (int32_t j = 0; j < size; j++) check(found[(size_t)j], given[(size_t)j]);
          if (HasFatalFailure()) return;
          if (size > 0) resume = found[(size_t)size - 1] + 1;
          if (size == count && resume > changeAt && rng() % 4 == 0) {
            passOver(resume);
            raise();
          }
        }
        passOver(upTo);
      }
    } else if (n < 8) {
      for (int32_t min = 0; min < maxDoc;) {
        int32_t max = std::min(maxDoc, min + 1 + (int32_t)(rng() % 6000));
        if (rng() % 4 == 0) {
          max = std::min(max, min + 4096);
          std::vector<uint64_t> bits(64);
          scorer->fillWindowBits(bits, min, max);
          for (int32_t doc = min; doc < max; doc++) {
            bool match = m < docs.size() && docs[m] == doc;
            bool found = (bits[(size_t)(doc - min) / 64] >> ((doc - min) % 64) & 1) != 0;
            ASSERT_TRUE(match ? found || scores[m] < floor : !found) << doc;
            m += match;
          }
          min = max;
          continue;
        }
        int32_t doc = scorer->advanceWindow(min, max);
        passOver(std::min(doc, max));
        if (doc < max) check(doc, scorer->score());
        if (HasFatalFailure()) return;
        if (doc > changeAt && rng() % 8 == 0) raise();
        // Some windows are asked for again.
        min = doc < max ? doc + 1 : rng() % 4 ? max : min;
      }
    } else {
      for (int32_t doc = scorer->next(); doc != PostingsReader::END;) {
        check(doc, scorer->score());
        if (HasFatalFailure()) return;
        if (doc > changeAt && rng() % 8 == 0) raise();
        int32_t target = doc + 1 + (int32_t)(rng() % 3 ? 0 : rng() % 6000);
        if (rng() % 2) {
          doc = scorer->next();
        } else {
          for (; m < docs.size() && docs[m] < target; m++) {}
          doc = target < maxDoc ? scorer->advance(target) : PostingsReader::END;
          if (target >= maxDoc) m = docs.size();
        }
      }
      passOver(maxDoc);
    }
    if (HasFatalFailure()) return;
  }
}

// Window by window: every document that has the floor, and what the windows hold in
// all, whatever is passed over.
void TypoToleranceTest::checkTally(Query::Weight& weight, IndexReader::Segment& segment,
                                   const std::vector<int32_t>& docs, const std::vector<float>& scores) {
  std::mt19937 rng((uint32_t)this->rng());
  int32_t maxDoc = segment.maxDoc();
  if (docs.empty()) return;
  for (int n = 0; n < 12; n++) {
    MemPool pool;
    RAMBitDocSet some(maxDoc);
    std::vector<int32_t> few;
    for (int32_t doc = 0; doc < maxDoc; doc++) {
      if (rng() % 3) some.mutableBits().set(doc);
      if (rng() % 30 == 0) few.push_back(doc);
    }
    ArrDocSet array(std::move(few));
    DocSet* filter = std::array<DocSet*, 3>{nullptr, &some, &array}[(size_t)n % 3];
    auto* supplier = weight.scorerSupplier(pool, segment);
    auto plan = supplier->planBulk(Query::ScorerSupplier::BulkUse::SCORED_WINDOWS, {});
    BulkScorer* bulk = supplier->buildBulk(pool, plan);
    DocSetBuilder domain(maxDoc);
    int64_t enough[] = {INT64_MAX, INT64_MAX, (int64_t)(rng() % docs.size()), -1};
    MatchTally tally{.enough = enough[n % 4], .domain = n % 4 == 0 ? &domain : nullptr};
    ASSERT_TRUE(bulk->attachTally(&tally));
    // The highest ones let most be passed over.
    auto pick = [&] { return rng() % 2 ? scores[rng() % scores.size()] : std::ranges::max(scores); };
    auto isIn = [&](size_t m) { return filter == nullptr || filter->get(docs[m]); };
    float floor = std::numeric_limits<float>::lowest();
    int64_t expected = 0;
    size_t m = 0;
    ScoreWindow window;
    for (int32_t cursor = 0; cursor != PostingsReader::END && cursor < maxDoc;) {
      if (rng() % 3 == 0) floor = std::max(floor, pick());
      int32_t max = rng() % 3 ? maxDoc : std::min(maxDoc, cursor + 1 + (int32_t)(rng() % 9000));
      // A pause can be behind the cursor, too.
      if (rng() % 2) bulk->pauseAt((int32_t)(rng() % (uint32_t)maxDoc));
      int32_t next = bulk->scoreNextWindow(window, filter, cursor, max, floor);
      ASSERT_LT(cursor, next);
      cursor = next == PostingsReader::END ? max : next;
      int32_t i = 0;
      for (; m < docs.size() && docs[m] < cursor; m++) {
        if (!isIn(m)) continue;
        expected++;
        if (i < window.size && window.docs[(size_t)i] == docs[m]) {
          ASSERT_EQ(std::bit_cast<uint32_t>(scores[m]), std::bit_cast<uint32_t>(window.scores[(size_t)i])) << docs[m];
          i++;
        } else {
          ASSERT_LT(scores[m], floor) << docs[m];
        }
      }
      ASSERT_EQ(window.size, i);
      if (tally.counts()) {
        ASSERT_EQ(expected, tally.matches);
      } else {
        ASSERT_LT(tally.enough, expected);
      }
    }
    if (tally.domain == nullptr) continue;
    auto all = domain.build();
    ASSERT_EQ(tally.matches, all->card());
    for (size_t m = 0; m < docs.size(); m++) ASSERT_EQ(isIn(m), all->get(docs[m])) << docs[m];
  }
}

// Under a parent that multiplies each score with a factor of the document, every one
// that reaches the floor of the parent is given, and all are counted.
void TypoToleranceTest::checkFactors(Query::Weight& weight, IndexReader::Segment& segment,
                                     const std::vector<int32_t>& docs, const std::vector<float>& scores) {
  std::mt19937 rng((uint32_t)this->rng());
  struct Factors final : ScoreFloorProvider {
    std::vector<std::vector<uint8_t>> codes;
    std::vector<Coded> coded;
    std::vector<float> factors;
    float to = 0.0f;
    bool exact;

    bool floors(std::span<const int32_t> docs, std::span<float> out) override {
      if (!exact || !(to > 0.0f)) return false;
      for (size_t i = 0; i < docs.size(); i++) out[i] = Query::unscaleScoreFloor(to, factors[(size_t)docs[i]]);
      return true;
    }
    bool hasCeilings() const override { return true; }
    std::span<const Coded> ceilings() override { return coded; }
    float floor() const override { return to; }
  };
  if (docs.empty()) return;
  SearchOverridesGuard checks(TypoQuery::checkDropsForTests);
  int32_t maxDoc = segment.maxDoc();
  for (int n = 0; n < 8; n++) {
    MemPool pool;
    Factors by;
    // Without floors for single documents only what is given can be checked.
    TypoQuery::checkDropsForTests = by.exact = n % 2 == 0;
    // With factors that are much alike and a high floor the texts alone rule out parts
    // of a window, and without a count these are passed over before it is read.
    const bool alike = n >= 4;
    const bool counts = n / 2 % 2 == 0;
    by.factors.assign((size_t)maxDoc, 1.0f);
    float most = 1.0f;
    for (int column = 0; column < 1 + n / 2 % 3; column++) {
      auto& codes = by.codes.emplace_back((size_t)maxDoc);
      auto& highest = by.coded.emplace_back().highest;
      highest.fill(0.0f);
      const int used = 1 + (int)(rng() % 256);
      for (size_t doc = 0; doc < codes.size(); doc++) {
        codes[doc] = (uint8_t)(rng() % (uint32_t)used);
        float factor = std::exp2((alike ? 0.1f : 5.0f) * ((float)(rng() % 1000) / 1000.0f - 0.4f));
        highest[codes[doc]] = std::max(highest[codes[doc]], factor);
        by.factors[doc] *= factor;
      }
      most *= std::ranges::max(highest);
    }
    for (size_t c = 0; c < by.codes.size(); c++) by.coded[c].byDoc = by.codes[c].data();
    auto* supplier = weight.scorerSupplier(pool, segment);
    BulkScorer* bulk = supplier->buildBulk(pool, supplier->planBulk(Query::ScorerSupplier::BulkUse::SCORED_WINDOWS, {}));
    MatchTally tally{.enough = INT64_MAX};
    if (counts) { ASSERT_TRUE(bulk->attachTally(&tally)); }
    bulk->attachScoreFloors(&by);
    auto total = [&](size_t m) { return scores[m] * by.factors[(size_t)docs[m]]; };
    size_t m = 0;
    ScoreWindow window;
    for (int32_t cursor = 0; cursor != PostingsReader::END && cursor < maxDoc;) {
      if ((alike && cursor == 0) || rng() % 3 == 0) {
        float next = total(rng() % docs.size());
        for (int more = alike ? 100 : n; more > 0; more--) next = std::max(next, total(rng() % docs.size()));
        by.to = std::max(by.to, next);
      }
      int32_t max = rng() % 3 ? maxDoc : std::min(maxDoc, cursor + 1 + (int32_t)(rng() % 9000));
      float floor = by.to > 0.0f ? Query::unscaleScoreFloor(by.to, most * 1.0001f) : std::numeric_limits<float>::lowest();
      int32_t next = bulk->scoreNextWindow(window, nullptr, cursor, max, floor);
      cursor = next == PostingsReader::END ? max : next;
      int32_t i = 0;
      for (; m < docs.size() && docs[m] < cursor; m++) {
        bool given = i < window.size && window.docs[(size_t)i] == docs[m];
        if (total(m) >= by.to) {
          ASSERT_TRUE(given) << docs[m];
          ASSERT_EQ(std::bit_cast<uint32_t>(scores[m]), std::bit_cast<uint32_t>(window.scores[(size_t)i])) << docs[m];
        } else if (given) {
          ASSERT_LE(window.scores[(size_t)i], scores[m]) << docs[m];
        }
        i += given;
      }
      ASSERT_EQ(window.size, i);
      if (counts) { ASSERT_EQ((int64_t)m, tally.matches); }
    }
  }
}

// The best document of each window is not passed over if just its score is asked
// for: no limit is below it, although it is computed for the window as a whole.
void TypoToleranceTest::checkLimits(Query::Weight& weight, IndexReader::Segment& segment,
                                    const std::vector<int32_t>& docs, const std::vector<float>& scores) {
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  for (int32_t size : {256, 4096}) {
    for (size_t m = 0; m < docs.size();) {
      size_t best = m;
      for (int32_t window = docs[m] / size; m < docs.size() && docs[m] / size == window; m++) {
        if (scores[m] > scores[best]) best = m;
      }
      MemPool pool;
      auto* scorer = weight.createScorer(pool, segment);
      scorer->setMinCompetitiveScore(scores[best]);
      int32_t doc = scorer->advance(docs[best] / size * size);
      while (doc < docs[best]) doc = scorer->next();
      ASSERT_EQ(docs[best], doc);
      ASSERT_EQ(std::bit_cast<uint32_t>(scores[best]), std::bit_cast<uint32_t>(scorer->score())) << doc;
    }
  }
}

// Counts of some documents, or of some that match, at a time.
void TypoToleranceTest::checkCounts(Query::Context& context, const TypedPart& typed, int64_t places,
                                    const std::function<std::optional<Oracle::Count>(int32_t)>& expected) {
  for (bool matched : {true, false}) {
    const auto& counts = MatchCounts::make(context, typed, matched);
    int32_t base = 0;
    for (auto& segment : reader->segments()) {
      auto finest = (MatchKey)(rng() % 3);
      auto& counter = counts.reader(context.pool, segment, finest);
      std::vector<int32_t> asked;
      std::vector<int64_t> costs;
      uint32_t apart = rng() % 2 ? 3 : 40;
      size_t batch = 1 + rng() % 200;
      for (int32_t doc = (int32_t)(rng() % 5); doc < segment.maxDoc(); doc += 1 + (int32_t)(rng() % apart)) {
        if (livingOnly && docs[(size_t)(base + doc)].deleted) continue;
        auto of = expected(base + doc);
        if (!of && matched) continue;
        asked.push_back(doc);
        Oracle::Count count = of.value_or(Oracle::Count{.missing = (int32_t)places});
        for (auto key : {MatchKey::MISSING, MatchKey::TYPOS, MatchKey::SPACING}) {
          int64_t n = key == MatchKey::MISSING ? count.missing : key == MatchKey::TYPOS ? count.typos : count.spacing;
          auto range = counts.ranges()[(size_t)key];
          EXPECT_LE(range.least, n) << base + doc;
          EXPECT_GE(range.most, n) << base + doc;
        }
        costs.push_back(MatchCost::of(MatchKey::MISSING, count.missing)
                        + (finest >= MatchKey::TYPOS ? MatchCost::of(MatchKey::TYPOS, count.typos) : 0)
                        + (finest >= MatchKey::SPACING ? MatchCost::of(MatchKey::SPACING, count.spacing) : 0));
        counted += count.missing > 0 || count.typos > 0;
      }
      std::vector<int64_t> found(asked.size());
      for (size_t i = 0; i < asked.size(); i += batch) {
        size_t n = std::min(batch, asked.size() - i);
        counter.read(std::span(asked).subspan(i, n), std::span(found).subspan(i, n));
      }
      for (size_t i = 0; i < asked.size(); i++) {
        ASSERT_EQ(costs[i], found[i]) << base + asked[i] << " matched " << matched << " finest " << (int)finest;
      }
      base += segment.maxDoc();
    }
  }
}

// Every way to ask a scorer, against the reference's documents, scores and
// readings of each segment.
void TypoToleranceTest::checkScorers(const Oracle::Query& q, const Oracle::Rules& limits) {
  std::mt19937 rng((uint32_t)this->rng());
  Oracle oracle(docs, q, limits);
  Typed typed(q, limits);
  typed.words.rules.splitSample = 1 << 20;  // samples have tests of their own, the reference counts every document
  std::optional<Geometry> geometry;
  if (q.closeness > 0.0f) geometry.emplace(q, typed.written);
  std::vector<api::FieldProximity> settings;
  for (const auto& field : q.fields) {
    api::FieldProximity p{.factor = field.closeness, .completions = field.begun};
    if (field.name != "body_w") {
      p.start = field.start;
      p.whole = field.whole;
    }
    settings.push_back(p);
  }
  TypedProximity proximity{.weight = q.closeness, .fields = settings, .missing = q.missingCloseness};
  TypoQuery query(typed.words, q.tie, q.minMatch, q.omissions, nullptr, geometry ? &geometry->layout : nullptr,
                  geometry ? &proximity : nullptr);
  MemPool pool;
  Query::Context context(pool, *reader);
  query.validateLogical(context.planningContext());
  auto* scoring = query.createWeight(context, Query::NEED_SCORES, q.boost);
  auto* matching = query.createWeight(context, 0);
  if (q.places.size() <= 8) {
    checkCounts(context, TypedPart::of(pool, query), query.requiredPlaces(), [&](int32_t doc) { return oracle.counts(doc); });
    if (HasFailure()) return;
  }
  bool phrases = std::ranges::any_of(query.spellings(context).edges, [](const auto& edge) {
    return std::ranges::any_of(edge.spellings, [](const Spelling& s) {
      return s.kind == Spelling::Kind::SPLIT || s.kind == Spelling::Kind::NEIGHBORS;
    });
  });
  int32_t base = 0;
  for (auto& segment : reader->segments()) {
    SCOPED_TRACE(std::format("docs from {}", base));
    int32_t maxDoc = segment.maxDoc();
    std::vector<int32_t> expected;
    std::vector<Oracle::Match> matches;
    for (int32_t doc = 0; doc < maxDoc; doc++) {
      if (livingOnly && docs[(size_t)(base + doc)].deleted) continue;
      auto m = oracle.match(base + doc, Oracle::Paths::TEXT_WINNERS, true, true);
      if (!m) continue;
      expected.push_back(doc);
      matches.push_back(*m);
      corrected += m->parts[0].reading == Oracle::Reading::CORRECTED;
      joined += m->parts[0].unit->places == 2;
      lacking += m->lacks > 0;
    }
    base += maxDoc;
    matched += expected.size();
    auto sameScore = [&](size_t m, float score) {
      EXPECT_EQ(std::bit_cast<uint32_t>(matches[m].score), std::bit_cast<uint32_t>(score))
          << score << " but " << describe(matches[m]);
    };
    auto at = [&](int32_t doc) { return (size_t)(std::ranges::lower_bound(expected, doc) - expected.begin()); };
    auto scorer = [&](Query::Weight* weight) {
      auto* s = weight->createScorer(pool, segment);
      EXPECT_TRUE(s != nullptr || expected.empty());
      return s;
    };

    auto next = [&](Query::Scorer* s) {
      int32_t doc = s->next();
      while (livingOnly && doc != PostingsReader::END && docs[(size_t)(base - maxDoc + doc)].deleted) doc = s->next();
      return doc;
    };

    auto* pulled = (TypoQuery::Scorer*)scorer(scoring);
    if (pulled == nullptr) continue;
    auto* whole = (TypoQuery::Scorer*)scorer(matching);
    whole->onlyComplete();
    for (const auto& m : matches) {
      if (m.lacks > 0) continue;
      ASSERT_EQ(m.doc - (base - maxDoc), next(whole)) << describe(m);
      if (q.omissions > 0) {
        EXPECT_EQ(0, whole->lacks()) << describe(m);
      }
    }
    EXPECT_EQ(PostingsReader::END, next(whole));
    // With scores, for somebody who passes over documents that lack a word, and with a floor that rises.
    auto* passes = scoring->scorerSupplier(pool, segment);
    auto passing = passes->makePlanContext(Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max()));
    passing.passesLacking = true;
    auto* front = (TypoQuery::Scorer*)passes->resolve(pool, passing)->build(pool);
    std::vector<size_t> complete;
    for (size_t m = 0; m < matches.size(); m++) if (matches[m].lacks == 0) complete.push_back(m);
    float floor = 0.0f;
    size_t passed = 0;
    for (int32_t doc = next(front); doc != PostingsReader::END; doc = next(front)) {
      for (; passed < complete.size() && expected[complete[passed]] < doc; passed++) EXPECT_LT(matches[complete[passed]].score, floor);
      ASSERT_LT(passed, complete.size());
      ASSERT_EQ(expected[complete[passed]], doc);
      EXPECT_EQ(0, front->lacks());
      float score = front->score();
      if (score >= floor) sameScore(complete[passed], score);
      passed++;
      if (rng() % 4 == 0) front->setMinCompetitiveScore(floor = std::max(floor, score));
    }
    for (; passed < complete.size(); passed++) EXPECT_LT(matches[complete[passed]].score, floor);
    for (size_t m = 0; m < expected.size(); m++) {
      ASSERT_EQ(expected[m], next(pulled)) << describe(matches[m]);
      sameScore(m, pulled->score());
      EXPECT_EQ(matches[m].lacks, pulled->lacks()) << describe(matches[m]);
      if (typed.places.size() == (size_t)query.requiredPlaces() && matches[m].lacks == 0) {
        EXPECT_EQ((int)matches[m].parts[0].reading, (int)*pulled->reading()) << describe(matches[m]);
      }
    }
    EXPECT_EQ(PostingsReader::END, next(pulled));
    if (livingOnly && segment.hasDeletes()) continue;

    auto* skipped = scorer(scoring);
    for (int32_t target = (int32_t)(rng() % 9); target < maxDoc;) {
      size_t m = at(target);
      int32_t doc = skipped->advance(target);
      ASSERT_EQ(m == expected.size() ? PostingsReader::END : expected[m], doc);
      if (doc == PostingsReader::END) break;
      if (rng() % 2) sameScore(m, skipped->score());
      target = doc + 1 + (int32_t)(rng() % (rng() % 4 ? 10 : 700));
    }

    auto* blocks = scorer(scoring);
    std::vector<int32_t> found((size_t)maxDoc);
    std::vector<float> scores((size_t)maxDoc);
    size_t m = 0;
    for (int32_t upTo = 0; upTo < maxDoc;) {
      upTo = rng() % 4 ? std::min(maxDoc, upTo + (int32_t)(rng() % 600)) : maxDoc;
      for (int32_t n = 1, count; n > 0;) {
        count = 1 + (int32_t)(rng() % 300);
        n = blocks->fillScoreBlock(found.data(), scores.data(), count, upTo);
        ASSERT_TRUE(n == count || m + (size_t)n == at(upTo));
        for (int32_t j = 0; j < n; j++, m++) {
          ASSERT_EQ(expected[m], found[(size_t)j]);
          sameScore(m, scores[(size_t)j]);
        }
      }
    }
    EXPECT_EQ(expected.size(), m);

    for (bool required : {false, true}) {
      auto* applied = scorer(scoring);
      for (int32_t from = 0; from < maxDoc;) {
        found.clear();
        for (int32_t n = 1 + (int32_t)(rng() % 300); n > 0 && from < maxDoc; n--) {
          found.push_back(from);
          from += 1 + (int32_t)(rng() % 5);
        }
        auto candidates = found;
        scores.assign(found.size(), 1.5f);
        int32_t n = applied->applyToCandidates(found.data(), scores.data(), (int32_t)found.size(), required);
        int32_t j = 0;
        for (int32_t doc : candidates) {
          size_t hit = at(doc);
          bool match = hit < expected.size() && expected[hit] == doc;
          if (required && !match) continue;
          ASSERT_LT(j, n);
          EXPECT_EQ(doc, found[(size_t)j]);
          EXPECT_EQ(match ? 1.5f + matches[hit].score : 1.5f, scores[(size_t)j]);
          j++;
        }
        EXPECT_EQ(j, n);
      }
    }

    std::vector<float> all;
    for (const auto& m : matches) all.push_back(m.score);
    for (bool always : {false, true}) {
      SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
      TypoQuery::lookAheadForTests = always;
      checkFloors(*scoring, segment, expected, all);
      if (HasFailure()) return;
      checkTally(*scoring, segment, expected, all);
      if (HasFailure()) return;
      checkFactors(*scoring, segment, expected, all);
      if (HasFailure()) return;
    }
    checkLimits(*scoring, segment, expected, all);
    if (HasFailure()) return;

    uint32_t seed = rng();
    auto* asked = scorer(matching);
    auto* supplier = matching->scorerSupplier(pool, segment);
    bool resets = supplier->resolve(pool, supplier->makePlanContext(Query::Demand::fromLeadCost(maxDoc)))->supportsReset();
    EXPECT_NE(phrases, resets);
    using Bulk = Query::ScorerSupplier;
    EXPECT_EQ(resets, supplier->planBulk(Bulk::BulkUse::MATCH_WINDOWS, {}).supportsReposition() == Bulk::BulkAnswer::YES);
    for (uint32_t n = 0; n < 4; n++) {
      checkMembershipAsks(*asked, expected, maxDoc, seed + n);
      if (resets) asked->reset();
      else asked = scorer(matching);
    }
    for (int32_t start = 0; start < maxDoc;) {
      int32_t end = std::min(maxDoc, start + 1 + (int32_t)(rng() % 4096));
      std::vector<uint64_t> words(64);
      asked->fillWindowBits(words, start, end);
      for (int32_t doc = start; doc < end; doc++) {
        bool match = at(doc) < expected.size() && expected[at(doc)] == doc;
        ASSERT_EQ(match, words[(size_t)(doc - start) / 64] >> ((doc - start) % 64) & 1) << doc;
      }
      start = end + (int32_t)(rng() % 3 ? 0 : rng() % 200);
    }
    if (HasFailure()) return;
  }
}

TEST_F(TypoToleranceTest, proximityScorers) {
  auto& cache = luxirNode->getWordRows();
  auto cap = cache.limit();
  auto restore = scope_guard([&] { cache.setMaxBytes(cap); });
  cache.setMaxBytes(8 << 20);
  SearchOverridesGuard route(ClosenessSource::routeForTests);
  const std::string terms[] = {"spider", "man", "homecoming", "spiderman", "splash", "spiderlike",
                               "turnkey", "torn", "key", "installation", "keyinstallation",
                               "harry", "poter", "potter", "blad", "blade", "runner"};
  auto put = [&](size_t doc, std::string field, std::initializer_list<std::string_view> text) {
    auto& value = docs[doc].fields[std::move(field)].emplace_back();
    for (auto word : text) value.push_back({std::string(word), (int32_t)value.size()});
  };
  docs.resize(36);
  put(0, "title_w", {"spider", "man", "homecoming"});
  put(0, "body_w", {"spiderman"});
  put(1, "title_w", {"spider", "man"});
  put(1, "title_w", {"homecoming"});
  put(2, "title_w", {"turnkey", "installation"});
  put(2, "body_w", {"torn"});
  put(2, "body_w", {"key"});
  put(3, "title_w", {"keyinstallation"});
  put(4, "title_w", {"harry", "potter"});
  put(4, "body_w", {"harry"});
  put(5, "title_w", {"blade", "runner"});
  put(6, "title_w", {"blade"});
  put(6, "body_w", {"blade", "runner"});
  put(7, "title_w", {"spider", "spider", "homecoming"});
  put(8, "title_w", {"spider", "homecoming"});
  docs[8].fields["title_w"][0][1].position = 2;
  docs[8].intervals["title_w"] = {{0, 4}};
  put(9, "title_w", {"homecoming", "spider"});
  docs[9].deleted = true;
  put(10, "title_w", {"poter"});
  put(11, "body_w", {"harry", "potter"});
  put(12, "title_w", {"spider", "spiderlike", "spiderman"});
  put(13, "title_w", {"blade", "blad"});
  put(14, "title_w", {"man", "runner"});
  for (size_t i = 15; i < docs.size(); ++i) {
    for (auto field : {"title_w", "body_w", "note_w"}) {
      if (rng() % 3 == 0) continue;
      auto& value = docs[i].fields[field].emplace_back();
      if (i % 2 == 0) {
        value.push_back({i % 4 == 0 ? "blad" : "blade", 0});
        if (rng() % 3 == 0) put(i, field, {"blade", "runner"});
        continue;
      }
      int32_t position = 0;
      for (size_t n = 2 + rng() % 6; n > 0; --n) {
        value.push_back({terms[rng() % std::size(terms)], position});
        position += rng() % 7 == 0 ? 2 : 1;
      }
    }
    docs[i].deleted = rng() % 11 == 0;
  }

  size_t cross = docs.size();
  docs.emplace_back();
  put(cross, "title_w", {"runner", "runner", "blad"});
  put(cross, "note_w", {"blad"});
  put(cross, "note_w", {"runner", "homecoming"});
  size_t borrow = docs.size();
  for (size_t i = 0; i < borrow; ++i) {
    if (!docs[i].intervals.contains("title_w")) put(i, "title_w", {"tulip", "runner"});
    put(i, "note_w", {"runner", "homecoming"});
  }
  docs.emplace_back();
  put(borrow, "title_w", {"tulip"});
  put(borrow, "note_w", {"runner", "runner", "tulip"});
  for (size_t segmentSize : {docs.size(), size_t{12}}) {
    ASSERT_NO_FATAL_FAILURE(indexProximityScorers(segmentSize));
    auto* wordRows = reader->wordRows();
    for (auto field : FIELDS) wordRows->prime(reader->path(), field);
    wordRows->opened(*reader);
    cache.waitIdle();
    ClosenessSource::routeForTests = ClosenessSource::Route::AUTO;
    auto compare = [&](std::initializer_list<Oracle::Place> places, int32_t any = 0, int32_t omissions = 0) {
      Oracle::Query q{.places = places, .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 1.6f}},
                      .tie = 0.25f, .minMatch = any, .omissions = omissions, .lengths = {{4, 8}}};
      proximityFields(q);
      checkScorers(q);
    };
    ASSERT_NO_FATAL_FAILURE(compare({{"spider", 0, Oracle::Link::HYPHEN}, {"man", 1}, {"homecoming", 2}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"turn", 0, Oracle::Link::HYPHEN}, {"key", 1}, {"installation", 2}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"harry", 0}, {"poter", 1}}, 1));
    ASSERT_NO_FATAL_FAILURE(compare({{"spider", 0}, {.word = "homecoming", .position = 2, .trailing = 1}}, 0, 1));
    ASSERT_NO_FATAL_FAILURE(compare({{"blade", 0}, {"ru", 1, Oracle::Link::SPACE, false, true}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"blade", 0}, {"blad", 1, Oracle::Link::SPACE, false, true}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"blade", 0}, {"runnee", 1, Oracle::Link::SPACE, false, true}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"bladeru", 0, Oracle::Link::SPACE, false, true}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"spider", 0}, {"spider", 1, Oracle::Link::SPACE, false, true}}));
    ASSERT_NO_FATAL_FAILURE(compare({{"spider", 0}, {"spider", 1}}));
    for (auto field : {"title_w", "body_w"}) {
      Oracle::Query q{.places = {{"blade", 0}, {"ru", 1, Oracle::Link::SPACE, false, true}},
                      .fields = {{.name = field}}, .loosest = Oracle::Reading::TYPED};
      proximityFields(q);
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.fields[0].begun = !q.fields[0].begun;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      for (bool unfinished : {false, true}) {
        q.places = {{.word = "blad", .unfinished = unfinished}};
        q.boost = 1.37f;
        proximityFields(q);
        ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      }
    }
    for (bool unfinished : {false, true}) {
      Oracle::Query q{.places = {{.word = "blad", .unfinished = unfinished}},
                      .fields = {{.name = "title_w"}, {.name = "note_w", .weight = 1.0f / 3}},
                      .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
      proximityFields(q);
      auto score = [&](Oracle::Query query) {
        return Oracle(docs, std::move(query), rules()).match((int32_t)cross, Oracle::Paths::TEXT_WINNERS, true, true)->score;
      };
      auto title = q;
      title.fields.resize(1);
      auto note = q;
      note.fields.erase(note.fields.begin());
      EXPECT_GT(score(q), std::max(score(title), score(note)));
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.fields.push_back({.name = "body_w", .weight = 1.0f / 5});
      proximityFields(q);
      q.boost = 1.23f;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));

      q.places.front().word = "tulip";
      q.fields.resize(2);
      proximityFields(q);
      title = q;
      title.fields.resize(1);
      note = q;
      note.fields.erase(note.fields.begin());
      auto match = [&](const Oracle::Query& query) {
        return Oracle(docs, query, rules()).match((int32_t)borrow, Oracle::Paths::TEXT_WINNERS, true, true).value();
      };
      auto titleMatch = match(title);
      auto noteMatch = match(note);
      EXPECT_GT(noteMatch.text, titleMatch.text);
      EXPECT_GT(titleMatch.bonus, noteMatch.bonus);
      EXPECT_GT(match(q).score, std::max(titleMatch.score, noteMatch.score));
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));

      q.places.front().word = "poter";
      q.loosest = Oracle::Reading::CORRECTED;
      q.lengths = {{4, 8}};
      size_t before = corrected, total = matched;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      EXPECT_GT(corrected, before);
      EXPECT_GT(matched - total, corrected - before);
    }
    for (size_t repeat = 0; repeat < 36; ++repeat) {
      constexpr ClosenessSource::Route routes[] = {ClosenessSource::Route::AUTO, ClosenessSource::Route::CURSORS, ClosenessSource::Route::WINDOWS,
                                                  ClosenessSource::Route::ROWS, ClosenessSource::Route::TEXT, ClosenessSource::Route::MIXED};
      ClosenessSource::routeForTests = routes[repeat % std::size(routes)];
      std::vector<Oracle::Place> places;
      for (size_t i = 0, n = 1 + rng() % 4; i < n; ++i) {
        places.push_back({terms[rng() % std::size(terms)], (int32_t)i});
      }
      // Exercise each position route with a join and a split while the
      // document layouts, fields and shares vary.
      constexpr size_t each = std::size(routes);
      if (repeat < each) places = {{"spider", 0}, {"man", 1}};
      else if (repeat < 2 * each) places = {{"bladerunner", 0}};
      Oracle::Query q{.places = std::move(places), .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 0.6f},
                                                           {.name = "note_w", .weight = 0.4f}}};
      q.loosest = repeat < each ? Oracle::Reading::SPACING : Oracle::Reading::TYPED;
      q.replaceMissing = false;
      if (rng() % 3 == 0 && repeat >= 2 * each) {
        auto& last = q.places.back();
        last.word.resize(std::min<size_t>(last.word.size(), 4));
        last.unfinished = true;
      }
      if (rng() % 2) q.minMatch = 1;
      if (q.minMatch == 0) q.omissions = (int32_t)(rng() % 2);
      q.tie = (rng() % 2 ? 0.0f : 0.3f);
      proximityFields(q);
      auto decimal = [&] { return (float)(1 + rng() % 99) / 100.0f; };
      q.closeness = 1.0f + decimal();
      q.boost = 2.0f + decimal();
      for (auto& field : q.fields) {
        field.closeness = decimal();
        if (field.name == "body_w") continue;
        field.start = decimal();
        field.whole = decimal();
      }
      if (rng() % 2) randomFactors(q);
      SCOPED_TRACE(describe(q));
      SkipStatsScope stats;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      ASSERT_EQ(0, SkipStats::proximityOtherTexts);
    }
  }
}

// With a split, parts of a window whose texts are too long to be among the best are
// passed over before its postings are read, and the others are read in several runs.
// The long texts are side by side, enough of them to fill blocks of postings: the
// limits are those of the blocks.
TEST_F(TypoToleranceTest, splitsInPartsOfAWindow) {
  static constexpr const char* WORDS[] = {"blade", "runner", "spider", "man", "bladed", "sun", "moon", "star"};
  SkipStatsScope stats;
  for (int round = 0; round < 3; round++) {
    docs.assign(4200 + rng() % 1500, {});
    for (size_t i = 0; i < docs.size(); i++) {
      docs[i].deleted = rng() % 11 == 0;
      auto& title = docs[i].fields["title_w"].emplace_back();
      size_t first = rng() % 8 * 2;  // often two that are one word in the query
      if (first < 4) {
        for (size_t w : {first, first + 1}) title.push_back({WORDS[w], (int32_t)title.size()});
      }
      for (size_t n = 1 + rng() % 4; n > 0; n--) title.push_back({WORDS[rng() % std::size(WORDS)], (int32_t)title.size()});
      for (size_t n = i / 768 % 2 * 40; n > 0; n--) title.push_back({"water", (int32_t)title.size()});
    }
    ASSERT_NO_FATAL_FAILURE(indexProximityScorers(docs.size()));
    for (const char* split : {"bladerunner", "spiderman"}) {
      for (const char* begun : {"", "s", "mo"}) {
        Oracle::Query q{.places = {{.word = split}}, .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::SPACING, .replaceMissing = false};
        if (*begun) q.places.push_back({.word = begun, .position = 1, .unfinished = true});
        proximityFields(q);
        if (round == 2) randomFactors(q);
        SCOPED_TRACE(std::format("round {} {}", round, describe(q)));
        ASSERT_NO_FATAL_FAILURE(checkScorers(q));
        if (HasFailure()) return;
      }
    }
  }
  EXPECT_GT(SkipStats::typoCeilingRuns, 0);
}

TEST_F(TypoToleranceTest, proximityWithAnyFactors) {
  auto weights = rng;
  for (int round = 0; round < 8; round++) {
    words.emplace(rng);
    for (auto& word : words->all) {  // without marks, at which the schema breaks words
      auto letters = una::utf8to32u(word);
      std::erase_if(letters, [](char32_t c) { return !std::u32string_view(U"abce3\u00e9\u0436").contains(c); });
      word = letters.empty() ? "a" : una::utf32to8(letters);
    }
    docs.assign(round % 4 == 0 ? 3000 : 60 + rng() % 400, {});
    for (auto& doc : docs) {
      doc.deleted = rng() % 9 == 0;
      for (auto field : FIELDS) if (rng() % 3 != 0) write(doc, field, 8);
    }
    ASSERT_NO_FATAL_FAILURE(indexProximityScorers(docs.size() / (1 + rng() % 3) + 1));
    for (int i = 0; i < 16; i++) {
      auto q = randomQuery(1 + rng() % 4);
      std::erase_if(q.fields, [](const auto& field) { return field.name == "missing_w"; });
      q.tie = rng() % 2 ? 0.0f : 0.3f;
      q.foundNone = rng() % 4 == 0;
      if (rng() % 2) {
        auto& last = q.places.back();
        auto text = una::utf8to32u(last.word);
        last.word = una::utf32to8(text.substr(0, std::min<size_t>(text.size(), 1 + rng() % 3)));
        last.unfinished = true;
      }
      // Closeness is tested with fields of one group.
      bool complete = rng() % 5 != 0, typos = rng() % 4 != 0;
      for (auto& field : q.fields) {
        field.complete = complete;
        field.typos = typos;
      }
      proximityFields(q);
      randomFactors(q);
      randomPrefixLengthWeights(q, weights);
      SCOPED_TRACE(std::format("round {}: {}", round, describe(q)));
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      if (HasFailure()) return;
    }
  }
}

TEST_F(TypoToleranceTest, proximityWithOmissions) {
  const std::vector<Oracle::Value> values{
      {{"blade", 0}, {"runner", 1}}, {{"bladerunner", 0}}, {{"blade", 0}, {"runner", 3}},
      {{"blade", 0}, {"theatre", 1}}, {{"runner", 0}, {"violet", 1}},
      {{"movie", 0}, {"violet", 1}}, {{"blaze", 0}}, {{"movie", 0}, {"runner", 1}},
      {{"black", 0}, {"bird", 1}}, {{"blade", 0}, {"blackbird", 1}}};
  docs.resize(96);
  auto draw = [&]() { return values[rng() % values.size()]; };
  for (auto& doc : docs) {
    doc.fields["title_w"] = {draw(), draw()};
    if (rng() % 3) doc.fields["body_w"] = {draw()};
  }
  indexProximityScorers(32);
  SearchOverridesGuard guard(TypoQuery::checkDropsForTests, TypoQuery::exhaustiveProximityForTests);
  TypoQuery::checkDropsForTests = true;
  for (int trial = 0; trial < 12; ++trial) {
    SCOPED_TRACE(trial);
    Oracle::Query q{.places = {{"blade", 0}, {"runner", 1}, {"movie", 2}, {"violet", 3}, {"theatre", 4}},
                    .fields = {{"title_w"}}, .omissions = 1 + trial % 2, .lengths = {{4, 9}}};
    q.places.resize(3 + (size_t)trial % 3);
    if (trial % 4 == 1) q.places[2].word = "blade";
    if (trial % 4 >= 2) {
      q.places[0].word = "blaxe";
      q.replaceMissing = trial % 4 == 3;
    }
    if (trial % 3 == 0) {
      q.places.back().word = "t";
      q.places.back().unfinished = true;
    }
    if (trial % 3 == 1) {
      q.places[1].word = "ru";
      q.places[1].unfinished = true;
    }
    if (trial % 4 == 2) {
      q.places[1].runBreak = true;
      q.places[1].next = Oracle::Link::BARRIER;
    }
    if (trial % 2) {
      q.fields.push_back({.name = "body_w", .weight = 0.7f});
      q.tie = 0.2f;
    }
    proximityFields(q);
    q.fields[0].start = 0.15f;
    q.fields[0].whole = 0.4f;
    if (q.fields.size() > 1) q.fields[1].closeness = 0.35f;
    q.factors = {.readings = {1.0f, 0.7f, 0.4f}, .lacking = {1.0f, 0.2f, 0.04f}, .wholeWord = 1.3f};
    auto bounds = rules();
    bounds.everydayCount = std::array{10, 35, 60, 96}[rng() % 4];
    for (bool exhaustive : {false, true}) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q, bounds));
      if (HasFailure()) return;
    }
  }
}

TEST_F(TypoToleranceTest, everydayWordsWithOmissions) {
  docs.resize(8);
  for (size_t i = 0; i < docs.size(); ++i) {
    for (auto field : {"title_w", "body_w"}) {
      auto& value = docs[i].fields[field].emplace_back(Oracle::Value{{"very", 0}, {"common", i % 2 ? 1 : 4}});
      if (i < 2) value.insert(value.end(), {{"blade", 6}, {"runner", 7}});
    }
    docs[i].deleted = i == 5;
  }
  indexProximityScorers(docs.size());
  for (std::string_view field : {"title_w", "body_w"}) {  // the body has no closeness for begun words
    for (bool begun : {false, true}) {
      Oracle::Query q{.places = {{"very", 0}, {"xyzzy", 1}, {"common", 2}}, .fields = {{std::string(field)}},
                      .omissions = 1, .replaceMissing = false};
      if (begun) q.places.push_back({.word = "bladerun", .position = 3, .needed = true, .unfinished = true});
      proximityFields(q);
      auto plain = q;
      plain.missingCloseness = false;
      // How many documents a telling word may have. A deleted one counts in both numbers.
      for (auto [count, share] : {std::pair(7, 2), {8, 2}, {0, 2}, {0, 1}}) {
        SCOPED_TRACE(std::format("{} {} {} {}", field, begun, count, share));
        auto bounds = rules();
        bounds.everydayCount = count;
        bounds.everydayShare = share;
        ASSERT_NO_FATAL_FAILURE(checkScorers(q, bounds));
        auto score = [&](const auto& query) { return Oracle(docs, query, bounds).ranked().front().score; };
        if (begun || count == 8 || share == 1) EXPECT_GT(score(q), score(plain));
        else EXPECT_EQ(score(q), score(plain));
      }
    }
  }
}

TEST_F(TypoToleranceTest, positionReadsForOmissions) {
  docs.resize(2);
  docs[0].fields["title_w"] = {{{"blade", 0}, {"theatre", 1}}};
  docs[1].fields["title_w"] = {{{"blade", 0}, {"runner", 1}}};
  indexProximityScorers(docs.size());
  for (bool shortLast : {false, true}) {
    SCOPED_TRACE(shortLast);
    Oracle::Query q{.places = {{"blade", 0}, {"movie", 1},
                               {.word = shortLast ? "t" : "runner", .position = 2,
                                .needed = true, .unfinished = shortLast}},
                    .fields = {{"title_w"}, {"body_w"}}, .omissions = 1,
                    .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
    Typed typed(q, rules());
    Geometry geometry(q, typed.written);
    TypedProximity proximity;
    TypoQuery query(typed.words, q.tie, q.minMatch, q.omissions, nullptr, &geometry.layout, &proximity);
    MemPool pool;
    Query::Context context(pool, *reader);
    query.validateLogical(context.planningContext());
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    auto scorer = [&] { return weight->createScorer(pool, reader->segments().front()); };
    int32_t hit = shortLast ? 0 : 1;
    for (bool known : {false, true}) {
      SkipStatsScope stats;
      auto* s = scorer();
      ASSERT_NE(s, nullptr);
      if (known) {
        ASSERT_EQ(s->next(), hit);
        EXPECT_GT(s->score(), 0.0f);
      } else {
        int32_t doc = hit;
        float score = 0.0f;
        ASSERT_EQ(s->applyToCandidates(&doc, &score, 1, true), 1);
        EXPECT_GT(score, 0.0f);
      }
      EXPECT_EQ(SkipStats::proximityPositionDocs, shortLast ? 0 : 1);
      if (shortLast) { EXPECT_EQ(SkipStats::proximityTextCuts, 1); }
    }
    if (!shortLast) {
      SkipStatsScope stats;
      auto* s = scorer();
      ASSERT_NE(s, nullptr);
      float score = 0.0f;
      const float floor = 10.0f;
      EXPECT_EQ(s->applyToCandidatesWithFloors(&hit, &score, std::span(&floor, 1)), 0);
      EXPECT_EQ(SkipStats::proximityPositionDocs, 0);
      EXPECT_EQ(SkipStats::proximityTextCuts, 1);
    }
  }
}

TEST_F(TypoToleranceTest, rescoreWithPartialWordRows) {
  auto& cache = luxirNode->getWordRows();
  auto restore = scope_guard([&, cap = cache.limit()] { cache.setMaxBytes(cap); });
  cache.setMaxBytes(0);
  constexpr size_t segmentSize = 192;
  words.emplace(rng);
  docs.resize(2 * segmentSize + 24);
  for (auto& doc : docs) {
    doc.deleted = rng() % 11 == 0;
    for (auto field : FIELDS) {
      write(doc, field, 7);
      write(doc, field, 7);
      auto& value = doc.fields.at(std::string(field)).front();
      if (rng() % 3 == 0) for (auto& token : value) ++token.position;
    }
  }
  ASSERT_NO_FATAL_FAILURE(indexDocs(segmentSize, true));
  auto* tables = reader->wordRows();
  auto peak = [&](auto& segment) {
    auto* postings = segment.segmentCore().spaceReader(reader->path());
    return WordRowsPolicy::measure(*postings, *postings->fieldInfo("title_w"), [] { return false; })->peak;
  };
  auto segments = reader->segments();
  auto small = peak(segments.back());
  auto large = std::min(peak(segments[0]), peak(segments[1]));
  ASSERT_LT(small, large);

  struct Answer {
    std::vector<std::pair<std::string, uint32_t>> hits;
    std::tuple<std::optional<int64_t>, std::optional<int64_t>, bool> counts;
    std::vector<std::string> explain;
  };
  std::vector<Oracle::Query> queries;
  for (size_t i = 0; i < 12; ++i) {
    auto q = randomQuery(1 + i % 3);
    q.fields = {{.name = "title_w"}, {.name = "body_w", .weight = 0.7f}, {.name = "note_w"}};
    for (auto& place : q.places) place.word = words->all[rng() % 16];
    auto& last = q.places.back();
    auto prefix = una::utf8to32u(last.word);
    prefix.resize(std::min<size_t>(2, prefix.size()));
    last.word = una::utf32to8(prefix);
    last.unfinished = true;
    q.minMatch = 0;
    // A request that changes only spaces has corrections off, which these have not.
    if (q.loosest == Oracle::Reading::SPACING) q.loosest = Oracle::Reading::CORRECTED;
    proximityFields(q);
    queries.push_back(std::move(q));
  }
  auto run = [&](size_t i, Answer& answer) {
    const auto& q = queries[i];
    Typed typed(q, rules());
    Geometry geometry(q, typed.written);
    const std::array settings{
        api::FieldProximity{.start = 0.25f, .whole = 0.25f, .completions = true},
        api::FieldProximity{},
        api::FieldProximity{.start = 0.25f, .whole = 0.25f, .completions = true}};
    TypedProximity proximity{.weight = q.closeness, .fields = settings};
    TypoQuery query(typed.words, q.tie, q.minMatch, 0, nullptr, &geometry.layout, &proximity);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"json({{"query":{{"rescore":{{"query":{{"numbered_typo":{{"n":0,"threshold":700,"max_missing":1}}}},
         "expr":"score * (factor_i / 7)"}}}},"limit":5,"count_limit":{},"get_scores":true,"fields":["id"]}})json",
         i % 2 == 0 ? -1 : 13), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    ASSERT_OK(req);
    const auto& list = *req->docList();
    answer.counts = {list.found, list.found_complete, list.found_gte};
    if (list.row_count > 0) {
      auto ids = std::get<api::ColStr>(list.columns.at("id").kind).v;
      auto scores = std::get<api::ColFloat>(list.columns.at("_score_").kind).v;
      for (size_t hit = 0; hit < ids.size(); ++hit) answer.hits.emplace_back(ids[hit], std::bit_cast<uint32_t>(scores[hit]));
    }
    answer.explain = helper.getSearchEngine().explain(req->rawRequest(), {}).notes;
  };
  std::vector<Answer> absent(queries.size());
  for (size_t i = 0; i < queries.size(); ++i) ASSERT_NO_FATAL_FAILURE(run(i, absent[i]));

  for (bool partial : {true, false}) {
    SCOPED_TRACE(partial);
    tables->clear();
    cache.setMaxBytes(partial ? std::midpoint(small, large) : 8 << 20);
    for (auto field : FIELDS) {
      if (!partial || field == "title_w") tables->prime(reader->path(), field);
    }
    tables->opened(*reader);
    cache.waitIdle();
    auto before = cache.stats();
    for (size_t i = 0; i < queries.size(); ++i) {
      SCOPED_TRACE(i);
      Answer got;
      ASSERT_NO_FATAL_FAILURE(run(i, got));
      EXPECT_EQ(absent[i].hits, got.hits);
      EXPECT_EQ(absent[i].counts, got.counts);
      EXPECT_EQ(absent[i].explain, got.explain);
    }
    auto after = cache.stats();
    EXPECT_GT(after.lookupsWith, before.lookupsWith);
    if (partial) EXPECT_GT(after.lookupsWithout, before.lookupsWithout);
    else EXPECT_EQ(after.lookupsWithout, before.lookupsWithout);
    cache.waitIdle();
  }
}

void TypoToleranceTest::checkDecimalScorers(bool proximity) {
  SCOPED_TRACE(testing::UnitTest::GetInstance()->random_seed());
  constexpr size_t leaf = 192;
  docs.resize(leaf * 2);
  for (size_t i = 0; i < leaf; ++i) {
    for (auto field : FIELDS) {
      auto& value = docs[i].fields[std::string(field)].emplace_back();
      auto add = [&](std::string_view word) { value.push_back({std::string(word), (int32_t)value.size()}); };
      for (auto word : {"velvet", "lantern", "cobalt"}) {
        for (size_t n = rng() % 4; n > 0; --n) add(word);
      }
      for (size_t n = rng() % 6; n > 0; --n) add("dust");
      if (value.empty()) add("dust");
    }
    docs[leaf + i] = docs[i];
  }
  ASSERT_NO_FATAL_FAILURE(indexProximityScorers(leaf));
  auto decimal = [&] { return (float)(1 + rng() % 99) / 100.0f; };
  for (int32_t n = 0; n < 6; ++n) {
    SCOPED_TRACE(n);
    Oracle::Query q{.places = {{"velvet", 0}, {"lantern", 1}, {"cobalt", 2}},
                    .fields = {{.name = "title_w"}, {.name = "body_w"}, {.name = "note_w"}},
                    .tie = decimal(), .minMatch = n % 3, .loosest = Oracle::Reading::TYPED};
    if (proximity) {
      proximityFields(q);
      q.closeness = 0.5f + decimal();
    }
    q.boost = 2.0f + decimal();
    for (auto& field : q.fields) {
      field.weight = 0.5f + decimal();
      field.closeness = decimal();
      if (field.name == "body_w") continue;
      field.start = decimal();
      field.whole = decimal();
    }
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

TEST_F(TypoToleranceTest, decimalScorers) {
  checkDecimalScorers(false);
}

TEST_F(TypoToleranceTest, proximityDecimalScorers) {
  checkDecimalScorers(true);
}

TEST_F(TypoToleranceTest, proximityDecimalSharesAtTiedFloors) {
  for (int i = 0; i < 6; ++i) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {{{"blade", 0}, {"runner", 1}}};
  }
  for (size_t leaf : {docs.size(), size_t{2}}) {
    indexProximityScorers(leaf);
    Oracle::Query q{.places = {{"blade", 0}, {"runner", 1}}, .fields = {{.name = "title_w"}}};
    proximityFields(q);
    for (const auto& [start, whole] : {std::pair{0.1f, 0.2f}, {0.2f, 0.2f}, {0.45f, 0.1f}}) {
      q.fields[0].start = start;
      q.fields[0].whole = whole;
      const auto plain = std::format(R"({{"simple_query":{{"q":"blade runner","fields":["title_w"],"operator":"and",
                       "proximity":{{"start":{},"whole":{}}}}}}})", start, whole);
      for (float boost : {1.0f, 3.1f}) {
        q.boost = boost;
        const auto expected = Oracle(docs, q, rules()).ranked();
        ASSERT_GE(expected.size(), 3u);
        auto query = boost == 1.0f ? plain : std::format(R"({{"boost":{{"query":{},"boost":{}}}}})", plain, boost);
        for (const auto floor : {expected.front().score, std::nextafter(expected.front().score, 0.0f)}) {
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{},"min_score":{},"limit":3,
                           "get_scores":true,"fields":["id"],"count_limit":0}})", query, floor),
                            req->rawRequest(), req->mr);
          req->collection("main").execute(-2);
          ASSERT_OK(req);
          const auto* found = req->docList();
          ASSERT_NE(found, nullptr) << query << ' ' << floor << '\n' << req->toString();
          ASSERT_EQ(found->row_count, 3) << query << ' ' << floor;
          auto ids = std::get<api::ColStr>(found->columns.at("id").kind).v;
          auto scores = std::get<api::ColFloat>(found->columns.at("_score_").kind).v;
          for (size_t i = 0; i < ids.size(); ++i) {
            EXPECT_EQ(std::to_string(expected[i].doc), ids[i]);
            EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score), std::bit_cast<uint32_t>(scores[i]));
          }
        }
        ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      }
    }
  }
}

TEST_F(TypoToleranceTest, proximityAnyWordCorrectedAndBoosted) {
  for (int i = 0; i < 6; ++i) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {{{"blade", 0}, {"runner", 1}}};
  }
  indexProximityScorers(2);
  Oracle::Query q{.places = {{"blaxe", 0}, {"runnez", 1}}, .fields = {{.name = "title_w"}},
                  .minMatch = 1, .replaceMissing = false};
  proximityFields(q);
  q.fields[0].whole = 0.0f;  // A correction can reach the full upper share at the start.
  const auto corrected = Oracle(docs, q, rules()).ranked();
  ASSERT_EQ(docs.size(), corrected.size());
  for (const auto& hit : corrected) {
    ASSERT_TRUE(std::ranges::all_of(hit.parts, [](const auto& part) { return part.reading == Oracle::Reading::CORRECTED; }));
  }
  for (float boost : {1.0f, 3.0f, 2.7f, 3.1f, 0.91f}) {
    q.boost = boost;
    for (float weight : {0.73f, 1.0f, 1.17f}) {
      SCOPED_TRACE(std::format("{} {}", boost, weight));
      q.closeness = weight;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      if (HasFailure()) return;
    }
  }
}

TEST_F(TypoToleranceTest, proximityCompletePathFixtures) {
  docs = {{.fields = {{"title_w", {{{"spider", 0}, {"man", 1}, {"homecoming", 2}}}},
                      {"body_w", {{{"spiderman", 0}}}}}},
          {.fields = {{"title_w", {{{"spider", 0}, {"man", 1}}, {{"homecoming", 0}}}}}}};
  indexProximityScorers(2);
  Oracle::Query spider{.places = {{"spider", 0, Oracle::Link::HYPHEN}, {"man", 1}, {"homecoming", 2}},
                       .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 1.6f}}};
  proximityFields(spider);
  Oracle film(docs, spider, rules());
  ASSERT_EQ(film.ranked().front().doc, 0);
  ASSERT_EQ(film.ranked(Oracle::Paths::TEXT_WINNERS, false).front().doc, 1);
  ASSERT_NO_FATAL_FAILURE(checkScorers(spider));

  docs = {{.fields = {{"title_w", {{{"turnkey", 0}, {"installation", 1}}}},
                      {"body_w", {{{"torn", 0}}, {{"key", 0}}}}}},
          {.fields = {{"title_w", {{{"turnkey", 0}}, {{"installation", 0}}}},
                      {"body_w", {{{"torn", 0}}, {{"key", 0}}}}}},
          {.fields = {{"title_w", {{{"keyinstallation", 0}}}}}}};
  for (size_t perSegment : {3u, 2u}) {
    indexProximityScorers(perSegment);
    Oracle::Query turn{.places = {{"turn", 0, Oracle::Link::HYPHEN}, {"key", 1}, {"installation", 2}},
                       .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 1.3f}}, .lengths = {{4, 8}}};
    proximityFields(turn);
    auto match = Oracle(docs, turn, rules()).match(0);
    ASSERT_TRUE(match);
    EXPECT_EQ(match->parts.front().reading, Oracle::Reading::TYPED);
    ASSERT_NO_FATAL_FAILURE(checkScorers(turn));
  }
}

TEST_F(TypoToleranceTest, exactBegunSplitKeepsRawPostings) {
  docs = {{.fields = {{"body_w", {{{"blade", 0}, {"runner", 1}}}}}},
          {.fields = {{"body_w", {{{"blade", 0}, {"running", 1}}}}}, .deleted = true}};
  indexProximityScorers(docs.size());
  Oracle::Query q{.places = {{"bladeru", 0, Oracle::Link::SPACE, false, true}},
                  .fields = {{.name = "body_w"}}, .lengths = {{4, 8}}};
  proximityFields(q);
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
}

// They may be the documents that were counted, or be read in windows or all at once.
TEST_F(TypoToleranceTest, begunSplitsHoweverTheyAreRead) {
  using Docs = PrefixPair::Docs;
  SearchOverridesGuard guard(PrefixPair::docsForTests);
  for (int round = 0; round < 4; round++) {
    docs.assign(5000 + rng() % 5000, {});
    for (size_t i = 0; i < docs.size(); i++) {
      docs[i].deleted = round % 2 && rng() % 7 == 0;
      for (auto field : {"title_w", "body_w"}) {
        auto& value = docs[i].fields[field].emplace_back();
        for (int32_t position = 0, n = 1 + (int32_t)(rng() % 5); position < n; position += 1 + (int32_t)(rng() % 2)) {
          auto kind = rng() % 40;
          value.push_back({kind < 6 ? "blade" : kind < 8 ? "runner" : kind < 10 ? "ru" + std::to_string(rng() % 900)
              : kind == 10 ? "old" : "other", position});
        }
      }
    }
    indexProximityScorers(docs.size() / (1 + rng() % 2) + 1);
    for (auto from : {Docs::AUTO, Docs::WINDOWS, Docs::WHOLE, Docs::IN_DOMAIN}) {
      PrefixPair::docsForTests = from;
      for (int32_t before : {0, 1, 2}) {
        Oracle::Query q{.places = {{"bladeru", before, Oracle::Link::SPACE, false, true}},
                        .fields = {{.name = "title_w", .weight = 1.4f}, {.name = "body_w"}}, .tie = 0.1f};
        if (before > 0) q.places.insert(q.places.begin(), {"old", 0});
        if (before > 1) q.places.insert(q.places.begin() + 1, {rng() % 2 ? "runner" : "bladerunner", 1});
        q.omissions = before && round >= 2;
        proximityFields(q);
        SCOPED_TRACE(std::format("round {}, documents {}: {}", round, (int)from, describe(q)));
        checkScorers(q);
        ASSERT_FALSE(HasFailure());

        // Beside filters that leave many documents, and few, by the text alone.
        q.closeness = 0.0f;
        q.omissions = 0;
        Typed typed(q, rules());
        TypoQuery query(typed.words, q.tie, q.minMatch);
        numbered = {&query};
        auto clear = scope_guard([] { numbered.clear(); });
        auto all = Oracle(docs, q, rules()).ranked();
        for (std::string_view filter : {"cat_s:x", "group_i:7"}) {
          auto expected = all;
          std::erase_if(expected, [&](const Oracle::Match& hit) {
            return filter == "cat_s:x" ? hit.doc % 3 != 0 : groupOf((size_t)hit.doc) != 7;
          });
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0}}}},"filter":["{}"],"limit":10,
                                         "count_limit":-1,"get_scores":true,"fields":["id"]}})", filter), req->rawRequest(), req->mr);
          req->collection("main").execute(-2);
          ASSERT_OK(req);
          EXPECT_EQ((int64_t)expected.size(), req->docList()->found) << filter;
          expected.resize(std::min(expected.size(), (size_t)10));
          ASSERT_EQ((int32_t)expected.size(), req->docList()->row_count) << filter;
          if (expected.empty()) continue;
          auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
          for (size_t i = 0; i < ids.size(); i++) EXPECT_EQ(std::to_string(expected[i].doc), ids[i]) << filter;
        }
      }
    }
  }
  EXPECT_GT(matched, 1000u);
}

TEST_F(TypoToleranceTest, completionUsesHalfLengthNormalization) {
  docs = {{.fields = {{"title_w", {{{"redkil", 0}}}}}},
          {.fields = {{"title_w", {{{"red", 0}, {"kil", 1}}}}}},
          {.fields = {{"title_w", {{{"red", 0}, {"killer", 1}, {"from", 2}, {"old", 3},
                                    {"lost", 4}, {"city", 5}, {"returns", 6}}}}}}};
  Oracle::Query q{.places = {{"red", 0}, {"kil", 1, Oracle::Link::SPACE, false, true}},
                  .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::SPACING};
  for (size_t segmentSize : {docs.size(), size_t{2}}) {
    indexProximityScorers(segmentSize);
    proximityFields(q);
    q.closeness = 0.0f;
    auto expected = Oracle(docs, q, rules()).ranked();
    ASSERT_EQ(expected.size(), 3u);
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    q.closeness = 1.0f;
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

TEST_F(TypoToleranceTest, exactSpacingFillsAValue) {
  docs = {{.fields = {{"title_w", {{{"timecode", 0}}}}}},
          {.fields = {{"title_w", {{{"timecode", 0}, {"live", 1}}}}}},
          {.fields = {{"title_w", {{{"time", 0}, {"code", 10}}}}}}};
  for (int i = 0; i < 10; ++i) {
    docs.emplace_back().fields["title_w"] = {{{i % 2 ? "time" : "code", 0}}};
  }
  indexProximityScorers(8);
  Oracle::Query joined{.places = {{"time", 0}, {"code", 1}},
                       .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::SPACING};
  proximityFields(joined);
  auto joinedHits = Oracle(docs, joined, rules()).ranked();
  ASSERT_EQ(joinedHits.size(), 3u);
  EXPECT_EQ(joinedHits.front().doc, 0);
  constexpr std::array shares{0.5f, 0.25f, 0.0f};
  for (const auto& hit : joinedHits) {
    EXPECT_FLOAT_EQ(hit.bonus, hit.text * shares[(size_t)hit.doc]);
  }
  ASSERT_NO_FATAL_FAILURE(checkScorers(joined));

  docs = {{.fields = {{"title_w", {{{"black", 0}, {"bird", 1}}}}}},
          {.fields = {{"title_w", {{{"black", 0}, {"birder", 1}}}}}}};
  for (size_t segmentSize : {size_t{1}, size_t{2}}) {
    indexProximityScorers(segmentSize);
    Oracle::Query split{.places = {{"blackbird", 0}},
                        .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::SPACING};
    proximityFields(split);
    auto whole = Oracle(docs, split, rules()).match(0);
    ASSERT_TRUE(whole);
    EXPECT_FLOAT_EQ(whole->bonus, 0.5f * whole->text);
    ASSERT_NO_FATAL_FAILURE(checkScorers(split));

    split.places[0].unfinished = true;
    auto begun = Oracle(docs, split, rules()).match(1);
    ASSERT_TRUE(begun);
    EXPECT_FLOAT_EQ(begun->bonus, 0.25f * begun->text);
    ASSERT_NO_FATAL_FAILURE(checkScorers(split));
  }
}

TEST_F(TypoToleranceTest, proximityAcrossPriceBatches) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests);
  ClosenessSource::routeForTests = ClosenessSource::Route::WINDOWS;
  for (int32_t id = 0; id < 663; ++id) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {{{"blade", 0}, {id % 3 == 0 ? "ru" : "runner" + std::to_string(id % 57),
                                             1 + id % 2}}};
    doc.deleted = id % 13 == 0;
  }
  indexProximityScorers(docs.size());
  Oracle::Query q{.places = {{"blade", 0}, {"ru", 1, Oracle::Link::SPACE, false, true}},
                  .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::TYPED};
  proximityFields(q);
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  q.closeness = 0.7f;
  q.fields[0].closeness = 0.8f;
  q.fields[0].start = 0.0f;
  q.fields[0].whole = 0.6f;
  q.fields[0].begun = false;
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));

  Oracle::Query singleton{.places = {{"ru", 0, Oracle::Link::SPACE, false, true}},
                          .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::TYPED};
  proximityFields(singleton);
  ASSERT_NO_FATAL_FAILURE(checkScorers(singleton));
}

TEST_F(TypoToleranceTest, proximitySparsePathAcrossFields) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests);
  ClosenessSource::routeForTests = ClosenessSource::Route::WINDOWS;
  for (int32_t id = 0; id < 520; ++id) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {{{"beacon", 0}, {"chapter" + std::to_string(id), 1}}};
    if (id % 127 == 0) {
      if (id % 2 == 0) doc.fields["body_w"] = {{{"scarce", 0}}};
      else {
        auto& title = doc.fields["title_w"].front();
        title[0].position = 1;
        title[1].position = 2;
        title.insert(title.begin(), {"scarce", 0});
      }
    }
    doc.deleted = id == 254;
  }
  indexProximityScorers(260);
  Oracle::Query query{.places = {{"scarce", 0}, {"beacon", 1}, {"c", 2, Oracle::Link::SPACE, false, true}},
                      .fields = {{.name = "title_w"}, {.name = "body_w"}}, .loosest = Oracle::Reading::TYPED};
  proximityFields(query);
  ASSERT_NO_FATAL_FAILURE(checkScorers(query));
}

TEST_F(TypoToleranceTest, perFieldCorrectionsMatchAnEditOracle) {
  constexpr std::array<std::string_view, 3> names = {"title_w", "body_w", "note_w"};
  auto word = [&] {
    std::string value(4 + rng() % 3, 'a');
    for (auto& c : value) c = "abc01"[rng() % 5];
    return value;
  };
  std::array<std::set<std::string>, 3> terms;
  for (size_t f = 0; f < names.size(); ++f) {
    while (terms[f].size() < 20) terms[f].insert(word());
    for (const auto& value : terms[f]) {
      docs.push_back({.fields = {{std::string(names[f]), {{{value, 0}}}}}});
    }
  }
  indexDocs(15, true);

  auto distance = [](std::string_view a, std::string_view b, bool protectDigits) {
    int d[7][7];
    auto edits = [&](char c) { return !protectDigits || (c != '0' && c != '1'); };
    for (size_t i = 0; i <= a.size(); ++i) {
      for (size_t j = 0; j <= b.size(); ++j) {
        int best = i == 0 && j == 0 ? 0 : 99;
        if (i && edits(a[i - 1])) best = std::min(best, 1 + d[i - 1][j]);
        if (j && edits(b[j - 1])) best = std::min(best, 1 + d[i][j - 1]);
        if (i && j) {
          if (a[i - 1] == b[j - 1]) best = std::min(best, d[i - 1][j - 1]);
          else if (edits(a[i - 1]) && edits(b[j - 1])) best = std::min(best, 1 + d[i - 1][j - 1]);
        }
        if (i >= 2 && j >= 2 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]
            && edits(a[i - 1]) && edits(a[i - 2])) best = std::min(best, 1 + d[i - 2][j - 2]);
        d[i][j] = best;
      }
    }
    return d[a.size()][b.size()];
  };

  for (int rep = 0; rep < 180; ++rep) {
    auto typed = rep % 3 ? word() : *std::next(terms[0].begin(), rng() % terms[0].size());
    SCOPED_TRACE(typed);
    std::string upper = typed;
    for (auto& c : upper) c = (char)std::toupper((unsigned char)c);
    const std::array settings = {std::string("false"), std::string("[4]"),
        std::string(R"({"lengths":[4,5],"no_edits":"digits"})"),
        std::string(R"({"lengths":[4,5],"no_edits":"digit_words"})"),
        std::format(R"({{"no_edit_words":["{}"]}})", upper)};
    std::array<unsigned, 3> selected;
    std::string fields;
    for (size_t f = 0; f < names.size(); ++f) {
      selected[f] = rng() % 6;
      if (f) fields += ',';
      if (selected[f] == settings.size()) fields += std::format(R"("{}")", names[f]);
      else fields += std::format(R"({{"field":"{}","typos":{}}})", names[f], settings[selected[f]]);
    }
    std::pmr::monotonic_buffer_resource mr;
    api::Query wire;
    ASSERT_TRUE(api::read_json(wire, std::format(R"({{"simple_query":{{"q":"{}","fields":[{}],"typos":[4,5]}}}})",
                                               typed, fields), mr));
    MemPool pool;
    google::protobuf::Arena arena;
    ParseContext parse(pool, *reader->schema(), arena, CoerceContext{}, "search");
    auto* parsed = ProtobufQueryParser(parse).parse(wire);
    ASSERT_NE(parsed, nullptr);
    auto* query = dynamic_cast<TypoQuery*>(parsed);
    if (std::ranges::all_of(selected, [](unsigned policy) { return policy == 0; })) {
      EXPECT_EQ(query, nullptr);
      continue;
    }
    ASSERT_NE(query, nullptr);
    Query::Context context(pool, *reader);
    const auto& spellings = query->spellings(context);
    ASSERT_EQ(spellings.edges.size(), 1u);
    bool asTyped = std::ranges::any_of(terms, [&](const auto& dictionary) { return dictionary.contains(typed); });
    for (size_t f = 0; f < names.size(); ++f) {
      SCOPED_TRACE(names[f]);
      SCOPED_TRACE(selected[f]);
      std::set<std::string> actual, expected;
      for (const auto& s : spellings.edges[0].spellings) {
        if (s.kind == Spelling::Kind::CORRECTION && s.docFreq[f] != 0) {
          actual.emplace(s.term);
          EXPECT_EQ(s.allowedIn(Reading::TYPED), !asTyped);
        }
      }
      unsigned policy = selected[f];
      if (policy != 0 && policy != 4 && (policy != 3 || typed.find_first_of("01") == typed.npos)) {
        int reach = policy == 1 || typed.size() < 5 ? 1 : 2;
        for (const auto& term : terms[f]) {
          if (term != typed && distance(typed, term, policy == 2) <= reach) expected.insert(term);
        }
      }
      EXPECT_EQ(actual, expected);
    }
  }
}

TEST_F(TypoToleranceTest, fieldTyposInheritAndKeepCompleting) {
  docs = {{.fields = {{"title_w", {{{"cafe", 0}}}}}},
          {.fields = {{"body_w", {{{"cafe", 0}}}}}},
          {.fields = {{"title_w", {{{"rxt3080plus", 0}}}}}},
          {.fields = {{"body_w", {{{"rtx3080plus", 0}}}}}},
          {.fields = {{"body_w", {{{"cafemaker", 0}}}}}}};
  indexDocs(2, true);
  auto found = [&](std::string_view query) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{},"fields":["id"]}})", query), req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    EXPECT_OK(req);
    if (!req->ok() || !req->docList()->row_count) return std::set<std::string>{};
    auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    return std::set<std::string>(ids.begin(), ids.end());
  };
  EXPECT_EQ(found(R"({"simple_query":{"q":"cfae","typos":[4],"fields":[{"field":"title_w","typos":false},"body_w"]}})"),
            (std::set<std::string>{"1"}));
  EXPECT_EQ(found(R"({"simple_query":{"q":"cfae","fields":["title_w",{"field":"body_w","typos":[4]}]}})"),
            (std::set<std::string>{"1"}));
  EXPECT_EQ(found(R"({"instant_query":{"q":"cafe maker","relax":false,"prefix":false,
                       "fields":[{"field":"body_w","typos":false}]}})"), (std::set<std::string>{"4"}));
  EXPECT_EQ(found(R"({"instant_query":{"q":"cfae","relax":false,"prefix":false,"typos":false,
                       "fields":["title_w",{"field":"body_w","typos":[4]}]}})"), (std::set<std::string>{"1"}));
  EXPECT_EQ(found(R"({"instant_query":{"q":"rxt3080","relax":false,
                       "fields":[{"field":"title_w","typos":{"no_edit_words":["RXT3080"]}},
                                 {"field":"body_w","typos":{"no_edits":"digits"}}]}})"), (std::set<std::string>{"2"}));
  EXPECT_EQ(found(R"({"instant_query":{"q":"rxt3080","relax":false,
                       "fields":[{"field":"body_w","typos":{"no_edits":"digits"}}]}})"), (std::set<std::string>{"3"}));
  EXPECT_TRUE(found(R"({"instant_query":{"q":"rxt3080","relax":false,
                       "fields":[{"field":"body_w","typos":{"no_edit_words":["RXT3080"]}}]}})").empty());
}

TEST_F(TypoToleranceTest, proximityApiKeepsSimpleMembershipAndResolvesFields) {
  docs = {{.fields = {{"title_w", {{{"blade", 0}, {"runner", 1}}}}}},
          {.fields = {{"title_w", {{{"blade", 0}, {"runner", 9}}}}}},
          {.fields = {{"title_w", {{{"blade", 0}}}}, {"body_w", {{{"runner", 0}}}}}},
          {.fields = {{"title_w", {{{"bladerunner", 0}}}}}},
          {.fields = {{"title_w", {{{"blades", 0}, {"runner", 1}}}}}}};
  indexDocs(2, true);
  auto search = [&](std::string_view box, std::string_view q, std::string_view fields, std::string_view options) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"{}":{{"q":"{}","fields":{}{}}}}},"get_scores":true,"fields":["id"]}})",
                                  box, q, fields, options), req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    return req;
  };
  auto hits = [](const auto& req) {
    std::map<std::string_view, float> result;
    const auto& cols = req->docList()->columns;
    auto ids = std::get<api::ColStr>(cols.at("id").kind).v;
    auto scores = std::get<api::ColFloat>(cols.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); ++i) result.emplace(ids[i], scores[i]);
    return result;
  };
  constexpr auto fields = R"(["title_w", "body_w"])";
  for (auto q : {"blade runner", "+blade runner", "blade-runner", "blade | runner", "(blade runner)", "blade blade runner"}) {
    auto off = search("simple_query", q, fields, "");
    auto on = search("simple_query", q, fields, R"(,"proximity":true)");
    ASSERT_OK(off);
    ASSERT_OK(on);
    EXPECT_TRUE(std::ranges::equal(hits(off) | std::views::keys, hits(on) | std::views::keys)) << q;
  }
  // Settings of every field mean the same as those of the query, whatever that has.
  for (std::string_view typos : {"true", "false"}) {
    for (std::string_view spacing : {"true", "false"}) {
      auto each = std::format(R"([{{"field":"title_w","typos":{0},"spacing":{1}}},{{"field":"body_w","typos":{0},"spacing":{1}}}])",
                              typos, spacing);
      auto all = std::format(R"(,"proximity":true,"min_match":2,"typos":{},"spacing":{})", typos, spacing);
      for (auto q : {"blade and runner", "blade-runner runner", "blade | runner"}) {
        auto expected = search("simple_query", q, fields, all);
        ASSERT_OK(expected);
        for (std::string_view other : {"true", "false"}) {
          auto actual = search("simple_query", q, each, std::format(R"(,"proximity":true,"min_match":2,"typos":{0},"spacing":{0})", other));
          ASSERT_OK(actual);
          EXPECT_EQ(hits(expected), hits(actual)) << q << typos << spacing << other;
        }
      }
    }
  }
  constexpr auto offTitle = R"(["title_w", {"field":"title_w","proximity":false}, "body_w"])";
  auto off = search("simple_query", "blade runner", offTitle, "");
  auto disabled = search("simple_query", "blade runner", offTitle, R"(,"proximity":true)");
  auto on = search("simple_query", "blade runner", fields, R"(,"proximity":{"weight":2,"start":1,"whole":0})");
  ASSERT_OK(off);
  ASSERT_OK(disabled);
  ASSERT_OK(on);
  EXPECT_EQ(hits(off), hits(disabled));
  EXPECT_GT(hits(on).at("0"), hits(off).at("0"));
  EXPECT_EQ(hits(on).at("1"), hits(off).at("1"));
  auto notes = helper.getSearchEngine().explain(on->rawRequest(), {}).notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) {
    return note.contains("'title_w': weight 2") && note.contains("start share 1, whole share 0");
  }));
  EXPECT_FALSE(search("instant_query", "", R"([{"field":"body_w","proximity":{"start":0}}])",
                      R"(,"proximity":true)")->ok());
  EXPECT_FALSE(search("instant_query", "", R"([{"field":"title_w","proximity":false},{"field":"title_w","proximity":true}])",
                      R"(,"proximity":true)")->ok());
  EXPECT_FALSE(search("simple_query", "", fields, R"(,"proximity":{"weight":-1})")->ok());
}

TEST_F(TypoToleranceTest, proximityStepsWithFilterAndFacet) {
  docs = {{.fields = {{"title_w", {{{"other", 0}}}}}},
          {.fields = {{"title_w", {{{"dune", 0}, {"mess", 1}}}}}},
          {.fields = {{"title_w", {{{"dune", 0}, {"messiah", 1}}}}}},
          {.fields = {{"title_w", {{{"dune", 0}}}}}},
          {.fields = {{"title_w", {{{"messiah", 0}}}}}},
          {.fields = {{"title_w", {{{"dune", 0}, {"messiah", 2}}}}}},
          {.fields = {{"title_w", {{{"other", 0}}}}}},
          {.fields = {{"title_w", {{{"dune", 0}, {"messiah", 1}}}}}, .deleted = true}};
  indexDocs(2, true);
  auto run = [&](bool proximity, int32_t limit = 20) {
    auto req = localReq(helper.getSearchEngine());
    std::string json = std::string(R"({"query":{"instant_query":{"q":"dune mess","fields":["title_w"],)")
        + (proximity ? R"("proximity":{"weight":1.4,"start":0,"whole":0.75},)" : "") + R"("relax":{"typos_below":20,"missing_below":20,"max_missing":1}}},
        "filter":["cat_s:y","title_w:mess*"],"limit":20,"count_limit":-1,"get_scores":true,
        "fields":["id"],"ops":{"cats":{"field_facet":{"field":"cat_s"}}}})";
    json.replace(json.find(R"("limit":20)"), 10, std::format(R"("limit":{})", limit));
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    return req;
  };
  auto off = run(false);
  ASSERT_OK(off);
  auto& route = ClosenessSource::routeForTests;
  SearchOverridesGuard routeGuard(route);
  route = ClosenessSource::Route::CURSORS;
  auto on = run(true);
  ASSERT_OK(on);
  ASSERT_EQ(off->docList()->found, on->docList()->found);
  ASSERT_EQ(off->docList()->found_complete, on->docList()->found_complete);
  EXPECT_EQ(stepOf(*off).step, stepOf(*on).step);
  EXPECT_GT(stepOf(*on).step, 0);
  // The document with only messiah also passes both filters.
  for (const auto* req : {off.get(), on.get()}) {
    const auto* facet = req->docList()->ops.find("cats");
    ASSERT_NE(facet, nullptr);
    EXPECT_EQ((std::map<std::string, int64_t>{{"y", 4}}), counts(*(**facet).facetResult()));
  }
  Oracle::Query q{.places = {{"dune", 0}, {.word = "mess", .position = 1, .unfinished = true}},
                  .fields = {{.name = "title_w"}}, .omissions = 1};
  proximityFields(q);
  q.closeness = 1.4f;
  q.fields[0].start = 0.0f;
  q.fields[0].whole = 0.75f;
  Oracle oracle(docs, q);
  auto ids = std::get<api::ColStr>(on->docList()->columns.at("id").kind).v;
  auto scores = std::get<api::ColFloat>(on->docList()->columns.at("_score_").kind).v;
  ASSERT_EQ(ids.size(), 4u);
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("4")));
  for (size_t i = 0; i < ids.size(); ++i) {
    auto match = oracle.match(std::stoi(std::string(ids[i])));
    ASSERT_TRUE(match);
    EXPECT_EQ(std::bit_cast<uint32_t>(scores[i]), std::bit_cast<uint32_t>(match->score));
  }

  auto same = [&](const auto& other) {
    ASSERT_OK(other);
    EXPECT_EQ(off->docList()->found, other->docList()->found);
    EXPECT_EQ(stepOf(*on).step, stepOf(*other).step);
    auto otherIds = std::get<api::ColStr>(other->docList()->columns.at("id").kind).v;
    auto otherScores = std::get<api::ColFloat>(other->docList()->columns.at("_score_").kind).v;
    ASSERT_EQ(ids.size(), otherIds.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(ids[i], otherIds[i]);
      EXPECT_EQ(std::bit_cast<uint32_t>(scores[i]), std::bit_cast<uint32_t>(otherScores[i]));
    }
  };
  for (auto other : {ClosenessSource::Route::WINDOWS, ClosenessSource::Route::TEXT, ClosenessSource::Route::MIXED}) {
    SkipStatsScope stats;
    route = other;
    same(run(true));
    EXPECT_EQ(other != ClosenessSource::Route::WINDOWS, SkipStats::proximityTexts > 0);
    EXPECT_EQ(other != ClosenessSource::Route::TEXT, SkipStats::proximityUnionWalks > 0);
    EXPECT_EQ(0, SkipStats::proximityOtherTexts);
  }

  route = ClosenessSource::Route::AUTO;
  auto& cache = luxirNode->getWordRows();
  auto cap = cache.limit();
  auto restore = scope_guard([&] { cache.setMaxBytes(cap); });
  cache.setMaxBytes(8 * 1024 * 1024);
  auto before = cache.stats();
  // These small segments earn their builds from repeated positional misses.
  for (int i = 0; i < 12 && cache.stats().built == before.built; ++i) {
    same(run(true));
    cache.waitIdle();
  }
  EXPECT_GT(cache.stats().built, before.built);
  auto ready = cache.stats();
  route = ClosenessSource::Route::ROWS;
  same(run(true));
  EXPECT_GT(cache.stats().lookupsWith, ready.lookupsWith);
  auto queries = cache.stats();
  auto counted = run(true, 0);
  ASSERT_OK(counted);
  EXPECT_EQ(0, counted->docList()->row_count);
  EXPECT_EQ(queries.lookupsWith, cache.stats().lookupsWith);
  EXPECT_EQ(queries.lookupsWithout, cache.stats().lookupsWithout);
}

TEST_F(TypoToleranceTest, proximityCancelsInsideADocument) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests);
  proximitySchema();
  std::string body;
  for (int word = 0; word < 96; ++word) {
    auto token = "chapter" + std::to_string(word) + ' ';
    for (int n = 0; n < 64; ++n) body += token;
  }
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "0", "title_w", body),
                               flatdoc("id", "1", "title_w", body)}, UpdateMessage::COMMIT).success);

  using Route = ClosenessSource::Route;
  for (auto [route, signal] : {std::pair{Route::WINDOWS, "positionalUnionWalk"}, {Route::TEXT, "storedChunkDecoded"}}) {
    SCOPED_TRACE(signal);
    ClosenessSource::routeForTests = route;
    std::stop_source stop;
    auto req = localReq(helper.getSearchEngine());
    req->control.bindCancellation(stop.get_token());
    parseQueryRequest(R"({"query":{"instant_query":{"q":"c","fields":["title_w"],"proximity":true,
                             "typos":false,"relax":false}},"limit":10,"get_scores":true})",
                      req->rawRequest(), req->mr);
    Signal::listen(signal, [&](void*, void*, void*) -> void* {
      stop.request_stop();
      return nullptr;
    });
    auto remove = scope_guard([&] { Signal::unlisten(signal); });
    req->collection("main").execute(-2);
    EXPECT_TRUE(stop.stop_requested());
    EXPECT_EQ("request_cancelled", req->errorCode());
  }
}

TEST_F(TypoToleranceTest, proximityPrunedTies) {
  constexpr uint32_t leaf = NumColumnFormat::LEAF_ZONE_SIZE;
  constexpr uint32_t size = 2 * DocsEnumMeta::L1_DOCS + leaf;
  for (uint32_t id = 0; id < size; ++id) {
    auto& doc = docs.emplace_back();
    auto& values = doc.fields["title_w"];
    if (id < 30) values = {{{"th", 0}}};
    else if (id < 250) values = {{{"theme", 0}}};
    else if (id >= leaf && rng() % 3) {
      // Same norm as a short winner, in a zone with no eligible end.
      values = {{{"th", 0}}};
      doc.intervals["title_w"] = {{0, 3 + (int32_t)(rng() % 2)}};
    }
    else values = {{{"river", 0}, {"runner", 1}, {"runner", 2}, {"theme", 3}}};
    doc.deleted = id % 97 == 0;
  }
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests, TypoQuery::exhaustiveProximityForTests);
  TypoQuery::lookAheadForTests = true;
  for (auto [segmentSize, unfinished] : {std::pair{size, true}, {2 * leaf, true}, {size, false}}) {
    indexDocs(segmentSize, true);
    auto& segment = reader->segments().front();
    const auto* record = segment.segmentCore().spaceReader(reader->path())->fieldInfo("title_w");
    ValueIntervals<> ends(segment, *record, true, -1, 0);
    EXPECT_FALSE(ends.mayHaveSingleEnd(leaf, 2 * leaf, 1, 2));
    Oracle::Query q{.places = {{.word = "th", .unfinished = unfinished}}, .fields = {{.name = "title_w"}},
                    .loosest = Oracle::Reading::TYPED};
    proximityFields(q);
    auto live = docs;
    for (size_t i = 0; i < live.size(); ++i) live[i].deleted |= i % 3 == 0;
    auto expected = Oracle(live, q, rules()).ranked();
    for (bool exhaustive : {true, false}) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      SkipStatsScope stats;
      auto req = localReq(helper.getSearchEngine());
      int32_t limit = exhaustive ? 64 : 10;
      parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_w"],"proximity":true,
                         "typos":false,"relax":false}}}},"filter":["cat_s:y"],
                         "get_scores":true,"fields":["id"],"limit":{},"count_limit":{}}})",
                        unfinished ? "th" : "th ", limit, exhaustive ? -1 : 0),
                        req->rawRequest(), req->mr);
      req->collection("main").execute(-2);
      ASSERT_OK(req);
      auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
      auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
      ASSERT_EQ(ids.size(), (size_t)limit);
      if (exhaustive) {
        EXPECT_EQ(req->docList()->found, (int64_t)expected.size());
      }
      for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(expected[i].doc, std::stoi(std::string(ids[i])));
        EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score), std::bit_cast<uint32_t>(scores[i]));
      }
      if (!exhaustive && unfinished) {
        EXPECT_GT(SkipStats::typoDocsPassedOver, 0);
      }
    }
  }
}

// The hits of a scorer that is given the floor from the start.
void TypoToleranceTest::checkHitsAbove(const Oracle::Query& q, const std::vector<Oracle::Match>& ranked, float floor) {
  Typed typed(q, rules());
  Geometry geometry(q, typed.written);
  TypedProximity proximity;
  TypoQuery query(typed.words, q.tie, q.minMatch, q.omissions, nullptr, &geometry.layout, &proximity);
  MemPool pool;
  Query::Context context(pool, *reader);
  query.validateLogical(context.planningContext());
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto* scorer = weight->createScorer(pool, reader->segments().front());
  ASSERT_NE(scorer, nullptr);
  scorer->setMinCompetitiveScore(floor);
  std::map<int32_t, float> expected, got;
  for (const auto& hit : ranked) if (hit.score >= floor) expected[hit.doc] = hit.score;
  for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
    if (scorer->score() >= floor) got[doc] = scorer->score();
  }
  EXPECT_FALSE(expected.empty());
  EXPECT_EQ(expected, got);
}

TEST_F(TypoToleranceTest, proximityEssentialKinds) {
  for (int32_t id = 0; id < 2048; ++id) {
    docs.emplace_back().fields["title_w"] = {{{id % 89 == 0 ? "th" : "theme", 0}}};
  }
  // A literal at position one can miss the start while a different
  // completion at position zero earns it. Its lead term is too rare for gb21.
  docs.emplace_back().fields["title_w"] = {{{"thermos", 0}, {"th", 1}}};
  indexProximityScorers(docs.size());
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests, TypoQuery::exhaustiveProximityForTests);
  TypoQuery::lookAheadForTests = true;
  Oracle::Query q{.places = {{.word = "th", .unfinished = true}}, .fields = {{.name = "title_w"}},
                  .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  proximityFields(q);
  const auto expected = Oracle(docs, q, rules()).ranked();
  for (bool exhaustive : {false, true}) {
    TypoQuery::exhaustiveProximityForTests = exhaustive;
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":{"instant_query":{"q":"th","fields":["title_w"],"proximity":true,
                      "typos":false,"relax":false}},"get_scores":true,"fields":["id"],"limit":10,"count_limit":0})",
                      req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    ASSERT_OK(req);
    auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    ASSERT_EQ(ids.size(), 10u);
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(expected[i].doc, std::stoi(std::string(ids[i])));
      EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score), std::bit_cast<uint32_t>(scores[i]));
    }
  }

  TypoQuery::exhaustiveProximityForTests = false;
  SkipStatsScope stats;
  ASSERT_NO_FATAL_FAILURE(checkHitsAbove(q, expected, std::midpoint(expected.front().score, expected.back().score)));
  EXPECT_GT(SkipStats::proximityEssentialCuts, 0);
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
}

// Most values go on with stop words. By their lengths and words they could be whole, by their ends not, even
// if a frequent word came first. Of 64 in a row one is whole.
TEST_F(TypoToleranceTest, proximityEssentialEnds) {
  for (int32_t id = 0; id < 2048; ++id) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {{{"th", 0}}};
    doc.intervals["title_w"] = {{0, id % 50 == 0 ? 1 : 3}};
  }
  indexProximityScorers(docs.size());
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  Oracle::Query q{.places = {{.word = "th", .unfinished = true}}, .fields = {{.name = "title_w"}},
                  .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  proximityFields(q);
  const auto expected = Oracle(docs, q, rules()).ranked();
  SkipStatsScope stats;
  ASSERT_NO_FATAL_FAILURE(checkHitsAbove(q, expected, std::nextafter(expected.back().score, 1000.0f)));
  EXPECT_GT(SkipStats::proximityEssentialCuts, 1900);
}

TEST_F(TypoToleranceTest, proximityDenseShareBounds) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "title_w":{"type":"text","endpos":true,"analyzer":{"tokenizer":"whitespace",
      "filters":[{"name":"stop","params":{"words":["the"]}},"example_stack_x"]}}
  }})", arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  struct Sample { std::string_view title; Oracle::Value terms; int32_t end; };
  const Sample samples[] = {
      {"x", {{"x", 0}, {"y", 0}}, 1},
      {"x the", {{"x", 0}, {"y", 0}}, 2},
      {"y x", {{"y", 0}, {"x", 1}, {"y", 1}}, 2},
      {"red he", {{"red", 0}, {"he", 1}}, 2},
      {"red heat", {{"red", 0}, {"heat", 1}}, 2},
      {"red the heat", {{"red", 0}, {"heat", 2}}, 3},
      {"red heat the", {{"red", 0}, {"heat", 1}}, 3},
      {"heat red", {{"heat", 0}, {"red", 1}}, 2},
  };
  std::vector<Doc> indexed;
  for (size_t id = 0; id < 768; ++id) {
    const auto& sample = samples[id % std::size(samples)];
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = {sample.terms};
    doc.intervals["title_w"] = {{0, sample.end}};
    indexed.push_back(flatdoc("id", std::to_string(id), "title_w", std::string(sample.title)));
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  Oracle::Query q{.places = {{.word = "x"}, {.word = "y", .position = 1}},
                  .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  proximityFields(q);
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  q.places = {{.word = "red"}, {.word = "he", .position = 1, .unfinished = true}};
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  q.places.front().leading = 1;
  q.places.back().trailing = 1;
  ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  for (bool unfinished : {false, true}) {
    q.places = {{.word = "x", .unfinished = unfinished}};
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    q.places.front().trailing = 1;
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

TEST_F(TypoToleranceTest, proximitySingletonPassesOver) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "title_name":{"type":"text","endpos":true,"analyzer":{"tokenizer":"whitespace",
       "filters":[{"name":"stop","params":{"words":["the"]}}]}},
    "author_names":{"type":"text","endpos":true,"multi":"array"},
    "series_name":{"type":"text","endpos":true}
  }})", arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  constexpr int32_t size = 32768;
  std::vector<Doc> indexed;
  indexed.reserve(size);
  // A frequent lead lets "red a" earn whole credit. Stop-word holes
  // give some longer literals a smaller norm than these winners.
  const char* titles[] = {"amber red orchard and peach pear", "a the the",
                          "quiet red orchard under morning rain", "a red orchard and peach pear"};
  for (int32_t i = 0; i < size; ++i) {
    std::string title = i < 32 || i % 523 == 0 ? "red a" : i % 10 == 0 ? "atlas" : titles[i % 4];
    std::vector<std::string> authors{i % 5 != 1 ? "a lloyd" : "john dale", "june cole", "mary gray"};
    indexed.push_back(flatdoc("id", std::to_string(i), "title_name", title, "author_names", std::move(authors),
                              "series_name", i % 7 ? "a collection" : "short stories"));
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT, 1).success);
  ASSERT_EQ(helper.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);
  SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests);
  auto check = [&](std::string_view q, std::string_view fields, int32_t divisor = 20) {
    SCOPED_TRACE(std::format("query [{}], fields {}", q, fields));
    auto run = [&](bool exhaustive, int32_t limit, int32_t count) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":{}}}}},
                        "get_scores":true,"fields":["id"],"limit":{},"count_limit":{}}})",
                        q, fields, limit, count), req->rawRequest(), req->mr);
      req->collection("main").execute(-2);
      return req;
    };
    auto counted = run(true, 0, -1);
    ASSERT_OK(counted);
    ASSERT_TRUE(counted->docList()->found.has_value());
    int64_t matched = *counted->docList()->found;
    auto all = run(true, 10, 0);
    SkipStatsScope stats;
    auto pruned = run(false, 10, 0);
    ASSERT_OK(all);
    ASSERT_OK(pruned);
    EXPECT_EQ(all->docList()->found, pruned->docList()->found);
    EXPECT_EQ(all->docList()->found_complete, pruned->docList()->found_complete);
    EXPECT_EQ(all->docList()->found_gte, pruned->docList()->found_gte);
    auto& a = all->docList()->columns;
    auto& b = pruned->docList()->columns;
    EXPECT_TRUE(std::ranges::equal(std::get<api::ColStr>(a.at("id").kind).v,
                                   std::get<api::ColStr>(b.at("id").kind).v));
    auto before = std::get<api::ColFloat>(a.at("_score_").kind).v;
    auto after = std::get<api::ColFloat>(b.at("_score_").kind).v;
    ASSERT_EQ(after.size(), 10u);
    ASSERT_EQ(before.size(), after.size());
    for (size_t i = 0; i < after.size(); ++i) {
      EXPECT_EQ(std::bit_cast<uint32_t>(before[i]), std::bit_cast<uint32_t>(after[i]));
    }
    EXPECT_GT(SkipStats::typoDocsPassedOver, matched / 2);
    EXPECT_LT(SkipStats::typoDocsScored, matched / divisor);
  };
  for (auto fields : {R"(["title_name"])", R"(["title_name","series_name"])", R"(["title_name","author_names"])",
                     R"(["title_name","author_names","series_name"])"}) {
    for (auto q : {"a", "a "}) ASSERT_NO_FATAL_FAILURE(check(q, fields));
  }

  api::SchemaDef frequent;
  ASSERT_TRUE(api::read_json(frequent, R"({"fields":{
    "title_name":{"type":"text","endpos":true},"author_names":{"type":"text","endpos":true,"multi":"array"}
  }})", arena));
  constexpr int32_t frequentSize = 131072;
  // About seven percent match. Repeated title words give the impact
  // bound a high text price, but those titles cannot earn whole credit.
  for (bool titleWinners : {true, false}) {
    SCOPED_TRACE(titleWinners);
    helper.clear();
    helper.collection().updateSchema(frequent, api::SchemaRequest_::Mode::SET);
    indexed.clear();
    indexed.reserve(frequentSize);
    for (int32_t i = 0; i < frequentSize; ++i) {
      int32_t slot = i % 100;
      std::string_view title = "travels between the northern hills and the blue shore";
      if (slot < (titleWinners ? 6 : 7)) {
        title = i % 3 == 0 ? "fleurs de mer de ville de nuit" : "histoire de voyage de villes et de leur gente";
      }
      const char* name = "alice north";
      if (slot == 6 || (!titleWinners && slot < 2)) name = i % 3 ? "de witt" : "de";
      std::vector<std::string> authors{name, "jack pearl", "kim rose"};
      if (i < 20) {
        if (titleWinners) title = "de";
        else authors = {"de"};
      }
      indexed.push_back(flatdoc("id", std::to_string(i), "title_name", std::string(title),
                                "author_names", std::move(authors)));
    }
    ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT, 1).success);
    ASSERT_EQ(helper.getIndexWriter()->snapshots.readers.getReader()->segments().size(), 1u);
    ASSERT_NO_FATAL_FAILURE(check("de ", R"(["title_name","author_names"])", titleWinners ? 20 : 5));
  }

  helper.clear();
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  indexed.clear();
  // Each wide window has a short-value zone, away from its roughly
  // twenty matches. The parts can cut the matches with trailing holes.
  for (int32_t i = 0; i < 2 * size; ++i) {
    bool shortZone = i % DocsEnumMeta::L1_DOCS < (int32_t)NumColumnFormat::LEAF_ZONE_SIZE;
    const char* title = "quiet orchard under blue moon";
    if (i < 16) title = "cinder";
    else if (shortZone) title = "ember";
    else if (i % 192 == 0) title = "cinder the the";
    indexed.push_back(flatdoc("id", std::to_string(i), "title_name", title));
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT, 1).success);
  ASSERT_NO_FATAL_FAILURE(check("cinder ", R"(["title_name"])", 2));
}

TEST_F(TypoToleranceTest, proximityJointLengthsAndShares) {
  for (size_t i = 0; i < 408; ++i) {
    auto& doc = docs.emplace_back();
    auto& title = doc.fields["title_w"].emplace_back();
    int32_t gap = (int32_t)(rng() % 2);
    title = {{"reef", gap}, {i % 5 == 0 ? "he" : "heat", gap + 1}};
    int32_t length = i % 5 == 0 ? 2 : (int32_t)(rng() % 80) + 5;
    for (int32_t n = 2; n < length; ++n) {
      title.push_back({n % 7 == 0 ? "reef" : "water", gap + n});
    }
    doc.intervals["title_w"] = {{0, gap + length + (int32_t)(rng() % 2)}};
    if (i % 17 == 0) {
      title = {{"reef", 0}};
      doc.intervals["title_w"] = {{0, 1}};
    }
    if (i % 7 == 0) {
      doc.fields["note_w"] = {{{"reef", 0}, {"heat", 1}}};
    }
  }
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  for (size_t perSegment : {docs.size(), size_t{77}}) {
    indexProximityScorers(perSegment);
    Oracle::Query q{.places = {{.word = "reef"}, {.word = "he", .position = 1, .unfinished = true}},
                    .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::SPACING, .replaceMissing = false};
    proximityFields(q);
    for (float boost : {0.5f, 2.0f}) {
      q.closeness = boost;
      q.fields[0].start = boost == 0.5f ? 0.0f : 1.0f;
      q.fields[0].whole = boost == 0.5f ? 1.0f : 0.0f;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    }
    q.places[1].word = "r";
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));  // One token can match both slots, with no link.
    q.places[1].word = "he";
    q.omissions = 1;
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    q.fields.push_back({.name = "note_w", .weight = 2.0f});
    proximityFields(q);
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

TEST_F(TypoToleranceTest, completionJointLengths) {
  // A longer document can raise the term's tf ceiling without raising the
  // completion's price at that same length. Include two lossy norm ranges.
  for (int32_t i = 0; i < 512; ++i) {
    auto& doc = docs.emplace_back();
    auto& title = doc.fields["title_w"].emplace_back();
    int32_t length = i % 11 == 0 ? 2 : i % 3 == 0 ? 42 + i % 18 : 81 + i % 12;
    int32_t position = 0;
    for (int32_t f = 0; f < 1 + (i % 11 != 0 ? i % 4 : 0); ++f) title.push_back({"reef", position++});
    title.push_back({i % 3 == 0 ? "he" : "heat", position++});
    while (position < length) title.push_back({"water", position++});
    if (i % 15 == 0) doc.fields["body_w"] = {{{"heat", 0}}};
  }
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  for (size_t size : {docs.size(), size_t{61}}) {
    indexDocs(size, true);
    for (float weight : {0.5f, 1.0f}) {
      SCOPED_TRACE(weight);
      Oracle::Query q{.places = {{.word = "reef"}, {.word = "he", .position = 1, .unfinished = true}},
                      .fields = {{.name = "title_w", .prefixLengthWeight = weight}},
                      .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places[1].word = "r";
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places[1].word = "he";
      q.minMatch = 1;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.minMatch = 0;
      q.omissions = 1;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.omissions = 0;
      q.fields.push_back({.name = "body_w", .weight = 1.25f, .prefixLengthWeight = weight});
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    }
  }
}

TEST_F(TypoToleranceTest, completionMatchLengths) {
  const std::vector<Oracle::Value> titles[] = {
      {{{"red", 0}}},
      {{{"red", 0}, {"heat", 0}}},
      {{{"red", 0}, {"heat", 2}}},
      {{{"redheat", 0}}},
      {{{"heat", 0}, {"heat", 1}}},
      {{{"red", 0}, {"red", 1}, {"heat", 2}}},
      {{{"red", 0}}, {{"heat", 0}}},
  };
  for (size_t id = 0; id < 297; ++id) {
    auto& doc = docs.emplace_back();
    doc.fields["title_w"] = titles[id % std::size(titles)];
    if (id % 5 == 0) doc.fields["body_w"] = {{{"heat", 0}}};
  }
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  for (size_t perSegment : {docs.size(), size_t{45}}) {
    ASSERT_NO_FATAL_FAILURE(indexProximityScorers(perSegment));
    for (float weight : {0.5f, 1.0f}) {
      SCOPED_TRACE(weight);
      Oracle::Query q{.places = {{.word = "red"}, {.word = "he", .unfinished = true}},
                      .fields = {{.name = "title_w", .prefixLengthWeight = weight}},
                      .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places[1].word = "r";  // The same "red" token can cover both places.
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places[1] = {.word = "red"};
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places[1] = {.word = "heat"};
      q.loosest = Oracle::Reading::SPACING;  // A join needs no second token.
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places.emplace_back(Oracle::Place{.word = "other"});
      q.omissions = 1;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.omissions = 0;
      q.minMatch = 2;
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
      q.places.pop_back();
      q.fields.push_back({.name = "body_w", .prefixLengthWeight = weight});
      ASSERT_NO_FATAL_FAILURE(checkScorers(q));
    }
  }
}

TEST_F(TypoToleranceTest, completionScorers) {
  using Mode = MultiTermQuery::Weight::ScorerMode;
  auto& mode = MultiTermQuery::Weight::scorerModeForTests;
  SearchOverridesGuard guard(mode);
  auto weights = rng;
  for (auto selected : {Mode::FORCE_EAGER, Mode::FORCE_WINDOWED, Mode::FORCE_HEAP}) {
    mode = selected;
    SCOPED_TRACE((int)mode);
    words.emplace(rng);
    docs.assign(3 * 512, {});
    for (auto& doc : docs) {
      doc.deleted = rng() % 9 == 0;
      write(doc, "body_w", 8);
      if (rng() % 3 != 0) write(doc, "title_w", 4);
      doc.fields["tag_s"] = {{{words->any(rng), 0}}};
    }
    indexUncached(512);
    for (int i = 0; i < 12; i++) {
      auto q = randomQuery(2 + rng() % 2);
      q.fields = {{.name = "body_w", .weight = 1.5f}, {.name = "title_w"},
                  {.name = "tag_s", .weight = 0.7f, .value = true}};
      q.tie = i % 2 ? 0.0f : 0.3f;
      q.loosest = i % 3 == 0 ? Oracle::Reading::TYPED : Oracle::Reading::SPACING;
      q.replaceMissing = false;
      size_t caret = i % 2 ? q.places.size() - 1 : q.places.size() - 2;
      auto& place = q.places[caret];
      auto text = una::utf8to32u(place.word);
      place.word = una::utf32to8(text.substr(0, std::min<size_t>(text.size(), 1 + rng() % 3)));
      place.unfinished = true;
      place.needed = q.omissions != 0;
      randomPrefixLengthWeights(q, weights);
      SCOPED_TRACE(describe(q));
      checkScorers(q);
      ASSERT_FALSE(HasFailure());
    }
  }
  EXPECT_GT(matched, 100u);
}

// Words that exist beside others that differ by a letter. Some pairs of words are written
// often, and the rest meets by chance. The smaller samples miss some, but nothing is likely that
// is not in all documents.
TEST_F(TypoToleranceTest, likelyCorrections) {
  constexpr auto forms = std::to_array<std::array<const char*, 3>>({{"potter", "poter", "pottery"}, {"springs", "spring", "sprints"},
                                                                    {"content", "consent", "contents"}, {"harry", "hairy", "harris"}});
  auto any = [&] { return std::string(forms[rng() % forms.size()][rng() % 3]); };
  size_t free = 0, paid = 0, partly = 0;
  for (int round = 0; round < 12; round++) {
    std::array<std::pair<std::string, std::string>, 6> pairs;
    for (auto& pair : pairs) pair = {any(), any()};
    docs.assign(300 + rng() % 1500, {});
    for (auto& doc : docs) {
      doc.deleted = round % 2 && rng() % 6 == 0;
      for (auto field : {"title_w", "body_w"}) {
        auto& value = doc.fields[field].emplace_back();
        auto add = [&](const std::string& word) { value.push_back({word, (int32_t)value.size()}); };
        for (size_t n = 1 + rng() % 9; n > 0; n--) {
          if (rng() % 12 == 0) {
            const auto& [first, second] = pairs[std::min({rng() % 6, rng() % 6, rng() % 6})];
            add(first);
            add(second);
          } else {
            add(rng() % 40 == 0 ? any() : "other");
          }
        }
      }
    }
    indexProximityScorers(docs.size() / (1 + rng() % 4) + 1);
    for (int i = 0; i < 16; i++) {
      Oracle::Query q{.fields = {{.name = "title_w"}, {.name = "body_w", .weight = 1.5f}}, .foundNone = true};
      q.fields[1].typos = rng() % 4 != 0;
      q.fields[1].complete = rng() % 4 != 0;
      q.omissions = (int32_t)(rng() % 2);
      const auto& [first, second] = pairs[rng() % pairs.size()];
      std::vector<std::string> texts{rng() % 2 ? any() : first, rng() % 2 ? any() : second};
      if (rng() % 3 == 0) texts.insert(texts.begin() + (ptrdiff_t)(rng() % 3), any());
      for (auto& text : texts) {
        q.places.push_back({.word = text, .position = (int32_t)q.places.size(),
                            .next = rng() % 8 == 0 ? Oracle::Link::BARRIER : Oracle::Link::SPACE});
      }
      q.places.back().unfinished = rng() % 3 == 0;
      Oracle oracle(docs, q, rules());
      SCOPED_TRACE(std::format("round {}: {}", round, describe(q)));
      for (int64_t sample : {2048, 32768}) {
        Typed typed(q, rules());
        typed.words.rules.splitSample = sample;
        MemPool pool;
        Query::Context context(pool, *reader);
        const auto& edges = Spellings::choose(context, typed.words).edges;
        for (size_t p = 0; p < q.places.size(); p++) {
          auto edge = std::ranges::find_if(edges, [&](const auto& e) { return e.first == (int32_t)p && e.places == 1; });
          ASSERT_NE(edges.end(), edge);
          std::set<Reading> readings;
          for (const auto& s : edge->spellings) {
            if (s.kind != Spelling::Kind::CORRECTION) continue;
            auto expected = std::ranges::find_if(oracle.word(p).spellings, [&](const auto& e) {
              auto isIn = [](int64_t docFreq) { return docFreq > 0; };
              return e.kind == Oracle::Kind::CORRECTION && e.word == s.term && std::ranges::equal(e.docFreq, s.docFreq, {}, isIn, isIn);
            });
            ASSERT_NE(oracle.word(p).spellings.end(), expected) << s.term;
            if (sample == 32768 || s.from == Reading::TYPED) {
              EXPECT_EQ((int)expected->from, (int)s.from) << s.term << " for " << q.places[p].word << ", sample " << sample;
            }
            readings.insert(s.from);
          }
          free += readings.contains(Reading::TYPED);
          paid += readings.contains(Reading::CORRECTED);
          partly += readings.size() == 2;
        }
      }
      if (i % 4 == 0) {
        if (Oracle::spellingGroups(q.fields).size() == 1) proximityFields(q);
        if (rng() % 2) randomFactors(q);
        SCOPED_TRACE(describe(q));
        checkScorers(q);
      }
      ASSERT_FALSE(HasFailure());
    }
  }
  EXPECT_GT(free, 8u);
  EXPECT_GT(paid, 8u);
  EXPECT_GT(partly, 0u);
}

// Where both words are in more documents than a sample has, the estimates decide.
TEST_F(TypoToleranceTest, likelyCorrectionsFromSamples) {
  std::vector<Doc> bodies;
  for (int i = 0; i < 9000; i++) {
    constexpr auto texts = std::to_array({"harry potter", "harry of poter", "sprints potter", "harry potter", "harry of poter", "sprints poter"});
    bodies.push_back(flatdoc("body_w", std::string(texts[(size_t)i % 6]) + " of of of of of of of of of of of of"));
  }
  ASSERT_TRUE(helper.indexAll(bodies, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (int64_t sample : {1024, 2048, 32768}) {
    for (auto [neighbor, likely] : {std::pair("harry", true), {"sprints", false}}) {
      Oracle::Query q{.places = {{neighbor, 0}, {"poter", 1}}, .fields = {{.name = "body_w"}}, .foundNone = true};
      Typed typed(q, rules());
      typed.words.rules.splitSample = sample;
      MemPool pool;
      Query::Context context(pool, *reader);
      const auto& edges = Spellings::choose(context, typed.words).edges;
      const auto& spellings = std::ranges::find(edges, 1, &Spellings::Edge::first)->spellings;
      auto potter = std::ranges::find(spellings, std::string_view("potter"), &Spelling::term);
      ASSERT_NE(spellings.end(), potter);
      EXPECT_EQ(likely, potter->from == Reading::TYPED) << neighbor << ", sample " << sample;
    }
  }
  // What is read for all words together is limited.
  for (auto [reads, judged] : {std::pair(1, 0), {15000, 1}, {1 << 20, 2}}) {
    Oracle::Query q{.places = {{"harry", 0}, {"poter", 1}, {"harry", 2}, {"poter", 3}}, .fields = {{.name = "body_w"}}, .foundNone = true};
    Typed typed(q, rules());
    typed.words.rules.likelyReads = reads;
    MemPool pool;
    Query::Context context(pool, *reader);
    int free = 0;
    for (const auto& edge : Spellings::choose(context, typed.words).edges) {
      free += (int)std::ranges::count_if(edge.spellings, [](const auto& s) { return s.edits > 0 && s.from == Reading::TYPED; });
    }
    EXPECT_EQ(judged, free) << reads;
  }
}

// All documents with "potter" are in the first sample, "porter" needs more of them.
TEST_F(TypoToleranceTest, provenCorrectionsOutlastTheBudget) {
  std::vector<Doc> bodies;
  for (int i = 0; i < 9000; i++) {
    const char* name = i < 40 ? "harry potter" : i < 45 ? "harry of poter" : i % 3 ? "harry porter" : "harry of";
    bodies.push_back(flatdoc("body_w", std::string(name) + " of of of of of of of of of of of of of"));
  }
  ASSERT_TRUE(helper.indexAll(bodies, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (int64_t reads : {2090, 1 << 20}) {
    Oracle::Query q{.places = {{"harry", 0}, {"poter", 1}}, .fields = {{.name = "body_w"}}, .foundNone = true};
    Typed typed(q, rules());
    typed.words.rules.likelyReads = reads;
    MemPool pool;
    Query::Context context(pool, *reader);
    const auto& edges = Spellings::choose(context, typed.words).edges;
    std::set<std::string_view> free;
    for (const auto& s : std::ranges::find(edges, 1, &Spellings::Edge::first)->spellings) {
      if (s.edits > 0 && s.from == Reading::TYPED) free.insert(s.term);
    }
    EXPECT_EQ(reads == 2090 ? std::set<std::string_view>{"potter"} : std::set<std::string_view>({"porter", "potter"}), free);
  }
}

// The first sample is one block of 40. What it does not have is not likely, and what only it has
// is not confirmed.
TEST_F(TypoToleranceTest, likelyCorrectionsAreConfirmed) {
  constexpr int block = Postings::DOCS_BLOCK_SIZE, first = 13;
  for (auto [inFirst, inOthers] : {std::pair(true, true), {true, false}, {false, true}}) {
    helper.clear();
    std::vector<Doc> bodies;
    for (int i = 0; i < 40 * block; i++) {
      bool together = i / block == first ? inFirst : inOthers;
      bodies.push_back(flatdoc("body_w", std::string(together ? "harry potter" : "harry of potter") + " of poter of of of of of of of of of of of of"));
    }
    ASSERT_TRUE(helper.indexAll(bodies, UpdateMessage::COMMIT, 1).success);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
    Oracle::Query q{.places = {{"harry", 0}, {"poter", 1}}, .fields = {{.name = "body_w"}}, .foundNone = true};
    Typed typed(q, rules());
    typed.words.rules.splitSample = 16 * block;
    MemPool pool;
    Query::Context context(pool, *reader);
    const auto& edges = Spellings::choose(context, typed.words).edges;
    const auto& spellings = std::ranges::find(edges, 1, &Spellings::Edge::first)->spellings;
    auto potter = std::ranges::find(spellings, std::string_view("potter"), &Spelling::term);
    ASSERT_NE(spellings.end(), potter);
    EXPECT_EQ(inFirst && inOthers, potter->from == Reading::TYPED) << inFirst << inOthers;
  }
}

// Rare forms with a mark among the words that begin as typed.
TEST_F(TypoToleranceTest, marksOfALoneBeginning) {
  constexpr auto common = std::to_array({"the", "then", "that", "were", "west", "we", "red"});
  constexpr auto rare = std::to_array({"t.h", "t-h", "w.e", "we're", "th", "10,00", "1,000", "10001"});
  docs.resize(3 * 200);
  for (auto& doc : docs) {
    doc.deleted = rng() % 11 == 0;
    for (auto field : {"body_w", "title_w"}) {
      if (rng() % 5 == 0) continue;
      auto& tokens = doc.fields[field].emplace_back();
      for (size_t n = 1 + rng() % 4; n != 0; n--) {
        auto word = rng() % 12 == 0 ? rare[rng() % rare.size()] : common[rng() % common.size()];
        tokens.push_back({word, (int32_t)tokens.size()});
      }
    }
  }
  indexUncached(200);
  for (auto text : {"th", "we", "were", "1000"}) {
    for (bool lone : {true, false}) {
      Oracle::Query q{.places = {{.word = text, .unfinished = true}},
                      .fields = {{.name = "body_w"}, {.name = "title_w", .weight = 1.4f}}, .tie = 0.1f};
      q.fields[1].complete = rng() % 2;
      if (!lone) q.places.insert(q.places.begin(), {.word = "red", .position = -1});
      SCOPED_TRACE(describe(q));
      checkScorers(q);
      ASSERT_FALSE(HasFailure());
    }
  }
}

// Initials beside names and elsewhere, in one word, with points, and one by one.
TEST_F(TypoToleranceTest, rowsOfLetters) {
  using Docs = PrefixPair::Docs;
  SearchOverridesGuard overrides(ClosenessSource::routeForTests, PrefixPair::docsForTests);
  auto weights = rng;
  constexpr ClosenessSource::Route ROUTES[] = {ClosenessSource::Route::AUTO, ClosenessSource::Route::CURSORS, ClosenessSource::Route::WINDOWS,
                                               ClosenessSource::Route::ROWS, ClosenessSource::Route::TEXT, ClosenessSource::Route::MIXED};
  // The words are in more documents than the letters, or a split would find those anywhere.
  constexpr std::string_view INDEXED[] = {"c", "s", "j", "r", "cs", "cs", "cs", "cs", "csl", "c.s", "jr", "jr", "jr", "jr", "jrr",
                                          "j.r.r", "lewis", "lewin", "le", "fear", "f.e.a.r"};
  constexpr std::string_view TYPED[] = {"cs", "jrr", "jr", "rj", "sc", "rr", "lewis", "lewin", "lewiz", "lew", "l", "c", "s", "j", "r", "fear"};
  const std::vector<std::vector<std::string>> names = {{"c", "s", "lewis"}, {"lewis", "c", "s"}, {"j", "r", "r", "lewin"},
                                                       {"lewis", "j", "r"}, {"c", "s", "j", "r", "r"}};
  // Among other words lewin stands beside jrr far more often than by chance, and lewim never.
  const std::vector<std::vector<std::string>> likely = {{"jrr", "lewin"}, {"j", "r", "r", "lewin"}, {"lewim"}};
  size_t beside = 0, anywhere = 0, alone = 0, joined = 0, besideFree = 0;
  for (int round = 0; round < 16; round++) {
    const bool likelyRound = round % 4 == 3;
    const bool cached = round % 8 > 3;
    const uint32_t deletes = cached && rng() % 2 ? 1000 : 9;
    docs.assign(60 + rng() % 200, {});
    for (auto& doc : docs) {
      doc.deleted = rng() % deletes == 0;
      for (auto field : {"title_w", "body_w"}) {
        if (rng() % 4 == 0) continue;
        auto& value = doc.fields[field].emplace_back();
        for (size_t n = 1 + rng() % 3; n > 0; n--) {
          const auto& row = likelyRound ? likely : names;
          if (rng() % (likelyRound ? 12 : 5) == 0) for (const auto& word : row[rng() % row.size()]) value.push_back({word, (int32_t)value.size()});
          else value.push_back({likelyRound ? "other" : std::string(INDEXED[rng() % std::size(INDEXED)]), (int32_t)value.size()});
        }
      }
    }
    ASSERT_NO_FATAL_FAILURE(indexProximityScorers(docs.size() / (1 + rng() % 3) + 1));
    // Another reader has more deleted documents, and both use what either has put in the cache.
    auto other = std::pair(docs, reader);
    auto swapReaders = [&] { std::swap(docs, other.first), std::swap(reader, other.second); };
    if (cached) {
      setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
      other.second = reader;
      std::vector<std::string> deleted;
      for (size_t d = 0; d < docs.size(); d++) {
        if (docs[d].deleted || (!deleted.empty() && rng() % 9)) continue;
        docs[d].deleted = true;
        deleted.push_back(std::to_string(d));
      }
      helper.deleteByIds(deleted, UpdateMessage::COMMIT);
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_NE(other.second, reader);
      ASSERT_EQ(other.second->filterCache(), reader->filterCache());
      ASSERT_EQ(other.second->segments().size(), reader->segments().size());
    }
    for (int i = 0; i < 24; i++) {
      ClosenessSource::routeForTests = ROUTES[rng() % std::size(ROUTES)];
      PrefixPair::docsForTests = rng() % 4 ? Docs::AUTO : Docs::WINDOWS;
      if (rng() % 8 == 0) reader->filterCache()->clear();
      if (cached && rng() % 2) swapReaders();
      Oracle::Query q{.fields = {{.name = "title_w"}, {.name = "body_w", .weight = 0.7f}}, .tie = rng() % 2 ? 0.0f : 0.3f,
                      .foundNone = rng() % 4 == 0};
      if (rng() % 3 == 0) q.fields.pop_back();
      // Closeness is tested with fields of one group.
      bool closeness = rng() % 3 > 0, complete = rng() % 5 != 0, typos = rng() % 4 != 0;
      for (auto& field : closeness ? std::span(q.fields) : std::span(q.fields).last(1)) {
        field.complete = complete;
        field.typos = typos;
      }
      for (int32_t n = 1 + (int32_t)(rng() % 4); (int32_t)q.places.size() < n;) {
        q.places.push_back({.word = std::string(TYPED[rng() % std::size(TYPED)]), .position = (int32_t)q.places.size(),
                            .next = (Oracle::Link)(rng() % 5 > 1 ? 0 : rng() % 3)});
      }
      if (rng() % 2) q.places = {{"lewis", 0}, {"jr", 1}, {"lewin", 2}};
      if (rng() % 3 == 0) q.places = {{std::array{"cs", "jrr"}[rng() % 2], 0}, {std::array{"lewis", "lew", "lewiz"}[rng() % 3], 1}};
      if (rng() % 6 == 0) q.places = {{"cs", 0}, {"lewis", 1}, {"cs", 2}, {std::array{"lewin", "jr", "cs"}[rng() % 3], 3}};
      if (rng() % 6 == 0) q.places = {{std::array{"cs", "jrr", "jr"}[rng() % 3], 0}};
      if (rng() % 5 == 0) {
        q.places = {{"j", 0}, {"r", 1, rng() % 2 ? Oracle::Link::HYPHEN : Oracle::Link::SPACE}, {"r", 2}, {"l", 3}};
        if (rng() % 2) q.places.pop_back();
      }
      // The letters can be anywhere.
      const bool begun = rng() % 6 == 0;
      if (begun) q.places = {{"jrr", 0}, {std::array{"l", "le", "lew"}[rng() % 3], 1}};
      q.places.back().unfinished = begun || rng() % 2;
      q.loosest = (Oracle::Reading)(rng() % 3);
      if (likelyRound && rng() % 3) {
        q.places = {{"jrr", 0}, {"lewim", 1}};
        q.loosest = Oracle::Reading::CORRECTED;
        q.foundNone = true;
      }
      livingOnly = cached && q.places.back().unfinished;
      if (rng() % 3 == 0) q.minMatch = 1;
      else q.omissions = (int32_t)(rng() % 2);
      randomPrefixLengthWeights(q, weights);
      SCOPED_TRACE(std::format("round {}: {}", round, describe(q)));
      {
        Typed typed(q, rules());
        MemPool pool;
        Query::Context context(pool, *reader);
        const auto& spellings = Spellings::choose(context, typed.words);
        if (!q.places.back().unfinished && Oracle::spellingGroups(q.fields).size() == 1) {
          expectSame(Oracle(docs, q, rules()), q.places.size(), spellings, typed.words.rules.loosest);
        }
        expectSameSteps(*reader, typed.words);
        for (const auto& edge : spellings.edges) {
          joined += edge.places > 2 && writtenCount(edge) > 0;
          for (const auto& s : edge.spellings) {
            beside += s.beside.any();
            besideFree += s.from == Reading::SPACING && q.places.back().word == "lewim" && std::ranges::contains(s.beside.behind, std::string_view("lewin"));
            alone += s.kind == Spelling::Kind::SPLIT && q.places.size() == 1;
            anywhere += !s.inner.empty() && !s.beside.any() && q.places.size() > 1;
          }
        }
      }
      if (closeness) proximityFields(q);
      if (rng() % 2) randomFactors(q);
      SCOPED_TRACE(describe(q));
      for (int n = cached ? 2 : 1; n > 0; n--) {
        if (cached) swapReaders();
        SCOPED_TRACE(std::format("{} living documents", reader->liveDocs()));
        SkipStatsScope stats;
        checkScorers(q);
        ASSERT_FALSE(HasFailure());
        ASSERT_EQ(0, SkipStats::proximityOtherTexts);
      }
    }
  }
  EXPECT_GT(beside, 50u);
  EXPECT_GT(besideFree, 10u);
  EXPECT_GT(anywhere, 3u);
  EXPECT_GT(alone, 5u);
  EXPECT_GT(joined, 10u);
}

// The price of a row comes from a part of its documents.
TEST_F(TypoToleranceTest, rowsFromSamples) {
  docs.assign(6000, {});
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["title_w"].emplace_back();
    for (auto word : {i % 3 ? "c" : "s", i % 3 ? "s" : "c", "lewis"}) value.push_back({word, (int32_t)value.size()});
  }
  indexUncached(docs.size() / 2);
  Oracle::Query q{.places = {{"cs", 0}, {"lewis", 1}}, .fields = {{.name = "title_w"}}};
  for (int64_t sample : {2048, 32768, 1 << 20}) {
    Typed typed(q, rules());
    typed.words.rules.splitSample = sample;
    MemPool pool;
    Query::Context context(pool, *reader);
    const auto& cs = Spellings::choose(context, typed.words).edges.front().spellings;
    auto row = std::ranges::find(cs, Spelling::Kind::SPLIT, &Spelling::kind);
    ASSERT_NE(cs.end(), row);
    EXPECT_NEAR(4000, row->docFreq[0], sample < 1 << 20 ? 400 : 0) << sample;
  }
}

// A row that no document has is left out, beside a neighbor of more or fewer documents, too, as
// long as its documents are read.
TEST_F(TypoToleranceTest, rowsThatAreNowhere) {
  SearchOverridesGuard overrides(PrefixPair::docsForTests);
  auto hasRow = [&](std::vector<Oracle::Place> places) {
    Oracle::Query q{.places = std::move(places), .fields = {{.name = "title_w"}}};
    Typed typed(q, rules());
    typed.words.rules.splitSample = 2048;
    MemPool pool;
    Query::Context context(pool, *reader);
    return std::ranges::contains(Spellings::choose(context, typed.words).edges.front().spellings, Spelling::Kind::SPLIT, &Spelling::kind);
  };
  docs.assign(6000, {});
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i].fields["title_w"] = {{{"c", 0}, {"other", 1}, {"s", 2}, {"lewis", 3}}};
    if (i % 4 == 0) docs[i].fields["title_w"].front().push_back({"carroll", 4});
  }
  indexUncached(docs.size() / 2);
  EXPECT_FALSE(hasRow({{"cs", 0}}));
  for (const char* neighbor : {"lewis", "lewiss", "carroll", "carrolll"}) {
    SCOPED_TRACE(neighbor);
    PrefixPair::docsForTests = PrefixPair::Docs::AUTO;
    EXPECT_FALSE(hasRow({{"cs", 0}, {neighbor, 1}}));
    PrefixPair::docsForTests = PrefixPair::Docs::WINDOWS;
    EXPECT_TRUE(hasRow({{"cs", 0}, {neighbor, 1}}));
  }
}

// A row is not looked up by letters or a neighbor of very many documents. And a word of
// very many is not T.H.E.
TEST_F(TypoToleranceTest, frequentWordsAreNoInitials) {
  docs.assign(60, {});
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["title_w"].emplace_back();
    for (auto word : {"a", "a", i % 3 ? "the" : "milne"}) value.push_back({word, (int32_t)value.size()});
    if (i < 5) value.push_back({"aa", 3});  // too many for a split of the usual kind
    if (i < 5) value.push_back({"zz", 6});
    if (i == 1) for (auto word : {"z", "z", "the"}) value.push_back({word, (int32_t)value.size() + 7});
    if (i < 1) value.push_back({"t.h.e", 4});
    if (i < 1) value.push_back({"a.a.a", 5});
  }
  indexUncached(docs.size());
  std::vector<std::string> notes;
  auto found = [&](std::vector<Oracle::Place> places, Spelling::Kind kind = Spelling::Kind::SPLIT) {
    Oracle::Query q{.places = std::move(places), .fields = {{.name = "title_w"}}};
    Oracle::Rules rules{.splitCount = 1, .splitShare = 1000};
    Typed typed(q, rules);
    MemPool pool;
    Query::Context context(pool, *reader);
    notes.clear();
    context.planningContext().proofNotes = &notes;
    const auto& spellings = Spellings::choose(context, typed.words);
    if (!q.places.back().unfinished) expectSame(Oracle(docs, q, rules), q.places.size(), spellings, typed.words.rules.loosest);
    return std::ranges::contains(spellings.edges.front().spellings, kind, &Spelling::kind);
  };
  using Notes = std::vector<std::string>;
  EXPECT_FALSE(found({{"aa", 0}}));
  EXPECT_EQ(Notes{"'aa': not read as initials anywhere in 'title_w', more than 25 documents have each letter"}, notes);
  EXPECT_FALSE(found({{"aa", 0}, {"the", 1}}));
  EXPECT_EQ("'aa': not read as initials beside 'the' in 'title_w', more than 25 documents have each of them", notes.back());
  EXPECT_TRUE(found({{"aa", 0}, {"milne", 1}}));
  EXPECT_TRUE(found({{"zz", 0}, {"the", 1}}));
  // What cannot be looked for anywhere is found once the word behind it is all there.
  EXPECT_TRUE(found({{"aa", 0}, {.word = "milne", .position = 1, .unfinished = true}}));
  EXPECT_FALSE(found({{"aa", 0}, {.word = "miln", .position = 1, .unfinished = true}}));
  EXPECT_FALSE(found({{"the", 0}}, Spelling::Kind::MARK));
  EXPECT_EQ(Notes{"'the': not read as initials, more than 10 documents have it"}, notes);
  EXPECT_TRUE(found({{"aaa", 0}}, Spelling::Kind::MARK));
}

int64_t notesOnFrequentNeighbors(const std::vector<std::string>& notes) {
  return std::ranges::count_if(notes, [](const auto& note) { return note.contains("not optional between"); });
}

// Where both neighbors of a word are in very many documents, it is needed.
TEST_F(TypoToleranceTest, frequentNeighborsNeedTheWordBetween) {
  const Oracle::Rules limits{.splitCount = 1, .splitShare = 1000};
  for (size_t many : {80, 81}) {
    SCOPED_TRACE(many);
    docs.assign(100, {});
    for (size_t i = 0; i < docs.size(); i++) {
      auto add = [&](const char* field, std::initializer_list<const char*> words) {
        auto& value = docs[i].fields[field].emplace_back();
        for (auto word : words) value.push_back({word, (int32_t)value.size()});
      };
      if (i >= many) add("title_w", {"one", "and"});
      else if (i % 3 == 0) add("title_w", {"often", "and", "one"});
      else add("title_w", {"one", "often"});
      if (i % 40 == 0) add("note_w", {"one", "often"});
    }
    indexProximityScorers(40);
    for (bool unfinished : {false, true}) {
      Oracle::Query q{.places = {{"one", 0}, {.word = "and", .position = 1, .between = true},
                                 {.word = unfinished ? "oft" : "often", .position = 2, .unfinished = unfinished}},
                      .fields = {{.name = "title_w"}, {.name = "note_w"}}};
      proximityFields(q);
      Typed typed(q, limits);
      MemPool pool;
      Query::Context context(pool, *reader);
      std::vector<std::string> notes;
      context.planningContext().proofNotes = &notes;
      const auto& spellings = Spellings::choose(context, typed.words).edges[1].spellings;
      auto pair = std::ranges::find(spellings, Spelling::Kind::NEIGHBORS, &Spelling::kind);
      ASSERT_NE(pair, spellings.end());
      EXPECT_EQ(many == 80, pair->docFreq[0] > 0);
      EXPECT_GT(pair->docFreq[1], 0);
      EXPECT_EQ(many == 80, notesOnFrequentNeighbors(notes) == 0) << testing::PrintToString(notes);
      checkScorers(q, limits);
    }
  }
}

// The limit is for the words that a reading allows: with the corrected ones there can be too many.
TEST_F(TypoToleranceTest, frequentCorrectionsNeedTheWordBetween) {
  const Oracle::Rules limits{.splitCount = 1, .splitShare = 1000};
  const std::pair<const char*, const char*> titles[] = {{"garden", "summer"}, {"gardens", "summers"}, {"gardens", "summer"}};
  docs.assign(100, {});
  for (size_t i = 0; i < docs.size(); i++) {
    auto [first, second] = titles[i % 3];
    docs[i].fields["title_w"] = {{{first, 0}, {second, 1}}};
    if (i % 10 == 0) docs[i].fields["title_w"][0].push_back({"and", 2});
  }
  indexProximityScorers(40);
  Oracle::Query q{.places = {{"garden", 0}, {.word = "and", .position = 1, .between = true}, {"summer", 2}},
                  .fields = {{.name = "title_w"}}};
  proximityFields(q);
  Typed typed(q, limits);
  MemPool pool;
  Query::Context context(pool, *reader);
  std::vector<std::string> notes;
  context.planningContext().proofNotes = &notes;
  auto spellings = Spellings::choose(context, typed.words).edges[1].spellings;
  auto neighbors = spellings | std::views::filter([](const Spelling& s) { return s.kind == Spelling::Kind::NEIGHBORS; });
  ASSERT_EQ(1, std::ranges::distance(neighbors));
  EXPECT_EQ(Reading::TYPED, neighbors.begin()->from);
  EXPECT_EQ(1, notesOnFrequentNeighbors(notes)) << testing::PrintToString(notes);
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) { return note.contains("'summer' with corrections in"); }));
  checkScorers(q, limits);
}

// A document can have the word written together with a neighbor, and the neighbors side by side.
TEST_F(TypoToleranceTest, wordBetweenNeighborsInAJoin) {
  constexpr std::string_view WORDS[] = {"red", "and", "blue", "blue", "redand", "andblue", "bluer", "end"};
  docs.assign(400, {});
  for (auto& doc : docs) {
    for (auto field : {"title_w", "body_w"}) {
      auto& value = doc.fields[field].emplace_back();
      for (size_t n = 1 + rng() % 5; n > 0; n--) value.push_back({std::string(WORDS[rng() % std::size(WORDS)]), (int32_t)value.size()});
    }
  }
  docs.push_back({.fields = {{"title_w", {{{"red", 0}, {"blue", 1}, {"andblue", 2}}}}}});
  indexProximityScorers(150);
  bool joins = false;
  for (int i = 0; i < 16; i++) {
    Oracle::Query q{.places = {{"red", 0}, {.word = "and", .position = 1, .between = true},
                               {.word = i % 4 == 3 ? "blu" : "blue", .position = 2, .unfinished = i % 4 == 3}},
                    .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 0.7f}}, .omissions = i % 3};
    if (rng() % 3 == 0) q.fields.pop_back();
    if (i % 2) proximityFields(q);
    if (i % 4 == 0) q.factors.readings = {1.0f, 1.0f, 1.0f};  // the join is the better path, if it costs nothing
    else if (rng() % 2) randomFactors(q);
    SCOPED_TRACE(describe(q));
    Oracle oracle(docs, q, rules());
    auto match = oracle.match((int32_t)docs.size() - 1);
    joins |= match && std::ranges::any_of(match->parts, [](const auto& part) { return part.unit->places == 2; });
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
  EXPECT_TRUE(joins);
}

// A segment may have the listed word nowhere, or only in another field. If no document has all of
// the words, no reading has to be looked at for one, but the factor of the last one still counts.
TEST_F(TypoToleranceTest, neighborsInASegmentWithoutTheWordBetween) {
  constexpr std::string_view TITLES[] = {"red blue", "red blue", "red gren", "blu green", "blue", "gren",
                                         "red and blue", "red blue green"};  // the last two only in the first segment
  constexpr std::string_view BODIES[] = {"and", "red", "other"};
  docs.assign(240, {});
  for (size_t i = 0; i < docs.size(); i++) {
    auto write = [&](const char* field, std::string_view text) {
      auto& value = docs[i].fields[field].emplace_back();
      for (auto word : text | std::views::split(' ')) value.push_back({std::string(word.begin(), word.end()), (int32_t)value.size()});
    };
    write("title_w", TITLES[rng() % (i < 80 ? 8 : 6)]);
    if (i >= 160) write("body_w", BODIES[rng() % 3]);
  }
  indexProximityScorers(80);
  for (int i = 0; i < 12; i++) {
    Oracle::Query q{.places = {{"red", 0}, {.word = "and", .position = 1, .between = true}, {"blue", 2}, {"green", 3}},
                    .fields = {{.name = "title_w"}, {.name = "body_w", .weight = 0.7f}},
                    .tie = i % 3 ? 0.0f : 0.3f, .omissions = 1 + i / 2 % 2};
    if (i % 2) proximityFields(q);
    if (i >= 6) randomFactors(q);
    SCOPED_TRACE(describe(q));
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

// How many documents the neighbors may have depends on those that are not deleted. So the query
// cache does not keep a segment's documents for a reader with others.
TEST_F(TypoToleranceTest, frequentNeighborsAfterDeletes) {
  docs.assign(200, {});
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["title_w"].emplace_back();
    value.push_back({i < 160 ? "the" : "and", 0});
    if (i < 160) value.push_back({"often", 1});
  }
  Oracle::Query q{.places = {{"the", 0}, {.word = "and", .position = 1, .between = true}, {"often", 2}},
                  .fields = {{.name = "title_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, {.splitCount = 1, .splitShare = 100});
  auto found = [&] {
    MemPool pool;
    TypoQuery query(typed.words, q.tie, q.minMatch);
    Query::Context context(pool, *reader);
    auto* use = context.getFilterUse(query);
    auto* weight = query.createWeight(context, 0);
    int64_t count = 0;
    for (auto& segment : reader->segments()) {
      auto docs = QueryPrep::materializeEffectiveFilter(*weight, use, *reader, segment, nullptr);
      count += docs.get() ? docs.get()->card() : 0;
    }
    return count;
  };
  indexDocs(docs.size());
  setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
  EXPECT_EQ(160, found());
  EXPECT_EQ(160, found());
  helper.deleteByIds({"199"}, UpdateMessage::COMMIT);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_EQ(0, found());
}

// Closeness can leave out the first "and" of "red and blue and", and then "red blue and" is all
// that was typed. So the only occurrence of the word can be that of the last place.
TEST_F(TypoToleranceTest, wordBetweenNeighborsTakesNoOccurrence) {
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  for (int i = 0; i < 300; i++) {
    auto& value = docs.emplace_back().fields["title_w"].emplace_back();
    for (size_t n = 1 + rng() % 5; n > 0; n--) {
      value.push_back({std::array{"red", "and", "blue", "andes"}[rng() % 4], (int32_t)value.size()});
    }
  }
  indexProximityScorers(150);
  for (bool unfinished : {false, true}) {
    Oracle::Query q{.places = {{"red", 0}, {.word = "and", .position = 1, .between = true}, {"blue", 2},
                               {.word = unfinished ? "an" : "and", .position = 3, .unfinished = unfinished}},
                    .fields = {{.name = "title_w"}}};
    proximityFields(q);
    ASSERT_NO_FATAL_FAILURE(checkScorers(q));
  }
}

TEST_F(TypoToleranceTest, caretCorrectionDistanceAndCounts) {
  auto add = [&](std::initializer_list<const char*> words) {
    auto& tokens = docs.emplace_back().fields["body_w"].emplace_back();
    for (auto word : words) tokens.push_back({word, (int32_t)tokens.size()});
  };
  add({"abcdxending"});
  add({"abcxx"});
  add({"abcxx"});
  indexDocs(2);
  Oracle::Query q{.places = {{.word = "abcde", .unfinished = true}},
                  .fields = {{.name = "body_w"}}, .lengths = std::pair(4, 5),
                  .loosest = Oracle::Reading::SPACING};
  ASSERT_TRUE(Oracle(docs, q, rules()).match(0).has_value());
  ASSERT_TRUE(Oracle(docs, q, rules()).match(1).has_value());
  checkScorers(q);

  docs.clear();
  for (int n = 0; n < 4; n++) add({"abcdea", "abcdeb"});
  for (int n = 0; n < 12; n++) add({"abcdxending"});
  indexDocs(6);
  q.lengths.reset();
  q.loosest = Oracle::Reading::CORRECTED;
  ASSERT_TRUE(Oracle(docs, q, rules()).match(4).has_value());
  checkScorers(q);

  docs.clear();
  add({"redabcdeword"});
  add({"red", "abcdxending"});
  indexDocs(1);
  q.places = {{"red", 0}, {.word = "abcde", .position = 1, .unfinished = true}};
  q.loosest = Oracle::Reading::SPACING;
  ASSERT_TRUE(Oracle(docs, q, rules()).match(0).has_value());
  ASSERT_TRUE(Oracle(docs, q, rules()).match(1).has_value());
  checkScorers(q);
}

TEST_F(TypoToleranceTest, completionPricesBeyondTheLastWindow) {
  using Mode = MultiTermQuery::Weight::ScorerMode;
  auto& mode = MultiTermQuery::Weight::scorerModeForTests;
  SearchOverridesGuard guard(mode);
  mode = Mode::FORCE_WINDOWED;
  docs.resize(128);
  for (size_t doc = 0; doc < docs.size(); doc++) {
    const char* term = doc == 90 ? "thane" : doc == 101 ? "thaw" : "other";
    docs[doc].fields["body_w"] = {{{term, 0}}};
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{.word = "tha", .unfinished = true}},
                  .fields = {{.name = "body_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  MemPool pool;
  Query::Context context(pool, *reader);
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto* scorer = weight->createScorer(pool, reader->segments().front());
  ASSERT_NE(nullptr, scorer);
  std::array<uint64_t, DocsEnumMeta::L1_DOCS / 64> bits{};
  scorer->fillWindowBits(bits, 0, 96);
  EXPECT_EQ(1ULL << (90 - 64), bits[1]);
  int32_t candidates[] = {90, 100, 101};
  float scores[3] = {};
  ASSERT_EQ(2, scorer->applyToCandidates(candidates, scores, 3, true));
  EXPECT_EQ(90, candidates[0]);
  EXPECT_EQ(101, candidates[1]);
  EXPECT_GT(scores[1], 0.0f);
}

TEST_F(TypoToleranceTest, correctedBeginningsSkipValueFields) {
  docs = {{.fields = {{"body_w", {{{"abcdxending", 0}}}}}},
          {.fields = {{"tag_s", {{{"abcdxending", 0}}}}}},
          {.fields = {{"tag_s", {{{"abcdehello", 0}}}}}},
          {.fields = {{"body_w", {{{"abcdx", 0}}}}}},
          {.fields = {{"tag_s", {{{"abcdx", 0}}}}}},
          {.fields = {{"tag_s", {{{"abcde", 0}}}}}}};
  indexDocs(1);
  Oracle::Query q{.places = {{.word = "abcde", .unfinished = true}},
                  .fields = {{.name = "body_w"}, {.name = "tag_s", .value = true}},
                  .lengths = std::pair(4, 6)};
  Oracle reference(docs, q, rules());
  EXPECT_TRUE(reference.match(0).has_value());
  EXPECT_FALSE(reference.match(1).has_value());
  EXPECT_TRUE(reference.match(2).has_value());
  checkScorers(q);

  q.places[0].unfinished = false;
  Oracle finished(docs, q, rules());
  EXPECT_TRUE(finished.match(3).has_value());
  EXPECT_FALSE(finished.match(4).has_value());
  EXPECT_TRUE(finished.match(5).has_value());
  checkScorers(q);
}

TEST_F(TypoToleranceTest, randomCaretSplits) {
  constexpr std::array left{"blade", "sky", "sun", "wind"};
  constexpr std::array right{"runner", "runners", "running", "runnerup", "road"};
  for (uint64_t seed : {841u, 4925u, 15311u}) {
    std::mt19937_64 random(seed);
    docs.assign(96, {});
    for (auto& doc : docs) {
      doc.deleted = random() % 11 == 0;
      for (auto field : {"body_w", "title_w"}) {
        auto& tokens = doc.fields[field].emplace_back();
        for (int j = 0, size = 2 + (int)(random() % 4); j < size; j++) {
          auto text = random() % 2 == 0 ? left[random() % left.size()] : right[random() % right.size()];
          tokens.push_back({text, j});
        }
        if (random() % 16 == 0) tokens.push_back({"bladerunnerup", (int32_t)tokens.size()});
      }
    }
    indexDocs(32);
    for (auto lead : left) {
      for (auto suffix : {"ru", "run", "runner"}) {
        for (auto reading : {Oracle::Reading::SPACING, Oracle::Reading::CORRECTED}) {
          auto text = std::string(lead) + suffix;
          Oracle::Query q{.places = {{.word = text, .unfinished = true}},
                          .fields = {{.name = "body_w"}, {.name = "title_w", .weight = 0.8f}},
                          .tie = 0.2f, .lengths = std::pair(100, 100), .loosest = reading};
          q.fields[random() % 2].complete = random() % 2 != 0;
          auto expected = Oracle(docs, q, rules()).ranked();
          bool filtered = reading == Oracle::Reading::CORRECTED;
          if (filtered) std::erase_if(expected, [](const Oracle::Match& hit) { return hit.doc % 3 == 0; });
          SCOPED_TRACE(describe(q));
          Typed typed(q, rules());
          TypoQuery query(typed.words, q.tie, q.minMatch);
          numbered = {&query};
          auto clear = scope_guard([] { numbered.clear(); });
          auto req = localReq(helper.getSearchEngine());
          std::string_view filter = filtered ? R"("filter":["cat_s:y"],)" : "";
          parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0}}}},{}"limit":10,
                          "count_limit":-1,"fields":["id"],"get_scores":true}})", filter),
                            req->rawRequest(), req->mr);
          req->collection("main").execute(-2);
          ASSERT_OK(req);
          ASSERT_EQ((int64_t)expected.size(), req->docList()->found);
          if (expected.empty()) continue;
          auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
          auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
          ASSERT_EQ(std::min(expected.size(), size_t(10)), ids.size());
          for (size_t i = 0; i < ids.size(); i++) {
            EXPECT_EQ(std::to_string(expected[i].doc), ids[i]);
            EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score), std::bit_cast<uint32_t>(scores[i]));
          }
        }
      }
    }
  }
}

TEST_F(TypoToleranceTest, randomCaretCorrections) {
  using Mode = MultiTermQuery::Weight::ScorerMode;
  auto& mode = MultiTermQuery::Weight::scorerModeForTests;
  SearchOverridesGuard guard(mode);
  for (auto selected : {Mode::FORCE_EAGER, Mode::FORCE_WINDOWED, Mode::FORCE_HEAP}) {
    mode = selected;
    docs.assign(768, {});
    for (auto& doc : docs) {
      doc.deleted = rng() % 13 == 0;
      for (auto field : {"body_w", "title_w"}) {
        if (rng() % 4 == 0) continue;
        auto& tokens = doc.fields[field].emplace_back();
        if (rng() % 3 != 0) tokens.push_back({"pocket", 0});
        auto term = std::string("abcdefg").substr(0, 4 + rng() % 4);
        term[rng() % term.size()] = (char)('a' + rng() % 7);
        if (rng() % 2) term += 'z';
        tokens.push_back({term, (int32_t)tokens.size()});
        if (rng() % 3 != 0) tokens.push_back({"atlas", (int32_t)tokens.size()});
      }
      doc.fields["tag_s"] = {{{"other", 0}}};
    }
    indexDocs(256);
    auto& readers = helper.getIndexWriter()->snapshots.readers;
    readers.testSetFilterCache(std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0}));
    reader = readers.getReader();
    for (int i = 0; i < 7; i++) {
      auto term = std::string("abcdefghijkl").substr(0, 4 + rng() % 5);
      if (i % 2) term[rng() % term.size()] = 'x';
      Oracle::Query q{.places = {{"pocket", 0}, {term, 1, Oracle::Link::SPACE, true, true}, {"atlas", 2}},
                      .fields = {{.name = "body_w"}, {.name = "title_w", .weight = 0.5f},
                                 {.name = "tag_s", .value = true}},
                      .tie = i % 2 ? 0.0f : 0.2f, .omissions = i % 2,
                      .lengths = i % 2 ? std::optional(std::pair(4, 6)) : std::nullopt};
      q.fields[rng() % 2].complete = rng() % 2 != 0;
      q.fields[rng() % 2].typos = rng() % 3 != 0;
      if (i % 3 == 0) q.places.pop_back();
      if (rng() % 2) randomFactors(q);
      SCOPED_TRACE(describe(q));
      checkScorers(q);
      ASSERT_FALSE(HasFailure());
    }
  }
  EXPECT_GT(corrected, 0u);
}

TEST_F(TypoToleranceTest, unfinishedWordsCanBeMissingInStepOne) {
  docs = {{.fields = {{"body_w", {{{"bound", 0}, {"for", 1}, {"glory", 2}}}}}},
          {.fields = {{"body_w", {{{"bond", 0}, {"for", 1}, {"glory", 2}}}}}},
          {.fields = {{"body_w", {{{"bound", 0}, {"for", 1}}}}}}};
  indexDocs(1);
  auto run = [&](std::string word, std::optional<int32_t> only, int32_t below) {
    Oracle::Query q{.places = {{"bound", 0}, {"for", 1},
                               {.word = std::move(word), .position = 2, .unfinished = true}},
                    .fields = {{.name = "body_w"}}, .omissions = 1};
    Typed typed(q, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    auto filter = only ? std::format(R"(["id:{}"])", *only) : "[]";
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0,"threshold":{},"max_missing":1}}}},
                         "filter":{},"limit":10,"count_limit":-1,"get_scores":true,"fields":["id"]}})", below, filter),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    if (req->ok()) {
      auto reference = docs;
      if (only) for (size_t i = 0; i < reference.size(); i++) reference[i].filtered = (int32_t)i != *only;
      if (below == 1) {
        q.loosest = Oracle::Reading::SPACING;
        q.omissions = 0;
      }
      Oracle oracle(std::move(reference), q);
      auto expected = oracle.ranked();
      EXPECT_EQ(expected.size(), req->docList()->row_count);
    }
    return req;
  };
  auto first = run("glore", {}, 1);
  ASSERT_OK(first);
  EXPECT_EQ(0, stepOf(*first).step);
  EXPECT_EQ(1, first->docList()->found);
  auto nonempty = run("glor", 0, 5);
  ASSERT_OK(nonempty);
  EXPECT_EQ(1, nonempty->docList()->found);
  auto mixed = run("glor", {}, 5);
  ASSERT_OK(mixed);
  EXPECT_EQ(1, stepOf(*mixed).step);
  EXPECT_EQ(3, mixed->docList()->found);
  EXPECT_LT(mixed->docList()->found_complete.value_or(3), 3);
  auto filtered = run("glore", 2, 5);
  ASSERT_OK(filtered);
  EXPECT_EQ(1, stepOf(*filtered).step);
  EXPECT_EQ(1, filtered->docList()->found);
  auto absent = run("zz", {}, 5);
  ASSERT_OK(absent);
  EXPECT_EQ(1, stepOf(*absent).step);
  EXPECT_GT(absent->docList()->found.value_or(0), 0);
}

TEST_F(TypoToleranceTest, completionOperations) {
  docs.resize(25);
  auto add = [&](size_t doc, std::initializer_list<const char*> text) {
    auto& field = docs[doc].fields["body_w"].emplace_back();
    for (auto word : text) field.push_back({word, (int32_t)field.size()});
  };
  add(0, {"dune", "mess"});
  add(1, {"dune", "messiah"});
  add(2, {"messiah"});
  add(3, {"dune"});
  add(4, {"dune", "messy"});
  docs[4].deleted = true;
  add(5, {"mess", "messiah"});
  add(6, {"dune", "messiah"});
  add(24, {"dune", "messenger"});
  indexDocs(8);
  Oracle::Query q{.places = {{"dune", 0}, {.word = "mess", .position = 1, .needed = true, .unfinished = true}},
                  .fields = {{.name = "body_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto clear = scope_guard([] { numbered.clear(); });

  auto run = [&](std::string_view settings) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0,"threshold":20,"max_missing":1}}}},
      "filter":["body_w:mess*"],"limit":20,"get_scores":true,"fields":["id"],{}}})", settings),
      req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    return req;
  };
  auto exact = run(R"("count_limit":-1,"highlight":{},"document_format":"rows")");
  ASSERT_OK(exact);
  ASSERT_EQ(6, exact->docList()->found);
  EXPECT_EQ(4, exact->docList()->found_complete);
  EXPECT_GT(stepOf(*exact).step, 0);
  std::string highlighted;
  ASSERT_TRUE(api::write_json(*exact->docList(), highlighted));
  EXPECT_NE(std::string::npos, highlighted.find("<em>mess</em>"));
  EXPECT_NE(std::string::npos, highlighted.find("<em>messiah</em>"));
  EXPECT_EQ(6, exact->docList()->row_count);
  auto sorted = run(R"("sort":"factor_i asc","count_limit":0)");
  ASSERT_OK(sorted);
  EXPECT_EQ(6, sorted->docList()->row_count);
  EXPECT_EQ(0, sorted->docList()->found.value_or(0));
  auto collapsed = run(R"("collapse":"group_i","count_limit":-1)");
  ASSERT_OK(collapsed);
  EXPECT_EQ(5, collapsed->docList()->row_count);
  auto facet = run(R"("count_limit":-1,"ops":{"cats":{"field_facet":{"field":"cat_s"}}})");
  ASSERT_OK(facet);
  const auto* cats = facet->docList()->ops.find("cats");
  ASSERT_NE(nullptr, cats);
  EXPECT_EQ((std::map<std::string, int64_t>{{"x", 3}, {"y", 3}}), counts(*(**cats).facetResult()));
  auto floor = run(R"("min_score":1,"count_limit":-1)");
  ASSERT_OK(floor);
  EXPECT_LT(floor->docList()->row_count, exact->docList()->row_count);
  EXPECT_NO_THROW(helper.getSearchEngine().explain(sorted->rawRequest(), {}).notes);
}

TEST_F(TypoToleranceTest, completionLimitIsAtomic) {
  for (auto term : {"mess", "messiah", "messenger", "messy"}) {
    docs.push_back({.fields = {{"body_w", {{{term, 0}}}}, {"title_w", {{{term, 0}}}}}});
  }
  indexDocs(2);
  Oracle::Query q{.places = {{.word = "mess", .unfinished = true}},
                  .fields = {{.name = "body_w"}, {.name = "title_w"}},
                  .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, rules());
  FilterCache cache({.minSegmentDocs = 0, .admissionThreshold = 1});
  ASSERT_TRUE(cache.onReaderPublished(*reader));
  for (auto [limit, quiet] : {std::pair{7, false}, std::pair{8, false},
                             std::pair{7, false}, std::pair{7, true}}) {
    SCOPED_TRACE(limit);
    SCOPED_TRACE(quiet);
    MemPool pool;
    std::vector<api::Warning> warnings;
    MultiTermBudget budget({.maxPostings = limit});
    auto uses = std::make_shared<FilterCache::UseRegistry>(&cache, *reader);
    Query::Context context(pool, *reader, {&budget}, &warnings, {}, uses);
    Query::PlanningContext::QuietScope planning(context.planningContext(), quiet);
    TypoQuery query(typed.words, q.tie, q.minMatch);
    query.validateLogical(context.planningContext());
    auto* weight = query.createWeight(context, 0);
    int32_t count = 0;
    for (auto& segment : reader->segments()) {
      if (auto* scorer = weight->createScorer(pool, segment)) {
        while (scorer->next() != DocsEnumMeta::END) count++;
      }
    }
    EXPECT_EQ(limit == 7 ? 1 : 4, count);
    ASSERT_EQ((size_t)(limit == 7 && !quiet), warnings.size());
    if (!warnings.empty()) {
      EXPECT_EQ("typo_tolerance_limited", warnings[0].code);
    }
  }
}

TEST_F(TypoToleranceTest, completionValues) {
  ASSERT_TRUE(helper.indexAll({
    flatdoc("id", "AB-123", "tag_s", "ZX-987"),
    flatdoc("id", "AB-124", "tag_s", "ab-123"),
    flatdoc("id", "ZZ-123", "tag_s", "AB-124"),
    flatdoc("id", "AB-12", "tag_s", "AB-12"),
  }, UpdateMessage::COMMIT).success);
  auto run = [&](const char* field, bool scored, const char* word = "AB-12") {
    Oracle::Query q{.places = {{.word = word, .unfinished = true}},
                    .fields = {{.name = field, .value = true}}};
    Typed typed(q, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    auto form = scored ? R"({"numbered_typo":{"n":0}})"
        : R"({"constant_score":{"query":{"numbered_typo":{"n":0}}}})";
    parseQueryRequest(std::format(R"({{"query":{},"get_scores":true,"count_limit":-1,"fields":["id"]}})", form),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    return req;
  };
  auto ids = run("id", true);
  ASSERT_OK(ids);
  ASSERT_EQ(3, ids->docList()->found);
  EXPECT_EQ("AB-12", std::get<api::ColStr>(ids->docList()->columns.at("id").kind).v.front());
  auto tags = run("tag_s", false);
  ASSERT_OK(tags);
  EXPECT_EQ(2, tags->docList()->found);
  auto withoutWhole = run("id", true, "AB-1");
  ASSERT_OK(withoutWhole);
  EXPECT_EQ(3, withoutWhole->docList()->found);
}

TEST_F(TypoToleranceTest, commonSplitRulesSeparateCachedChoicesAndFilters) {
  docs.resize(15);
  for (size_t i = 0; i < docs.size(); ++i) {
    auto& body = docs[i].fields["body_w"].emplace_back(asAn);
    if (i >= 12) body = Oracle::Value{{"asan", 0}};
  }
  indexDocs(5);
  setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
  auto scores = [&](int64_t share, int64_t ratio, bool filter, bool parallel = false) {
    Oracle::Query q{.places = {{"asan"}}, .fields = {{"body_w"}}};
    Typed typed(q, {.splitCount = 5, .commonSplitShare = share, .commonSplitRatio = ratio});
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    auto form = filter ? R"("query":"*:*","filter":[{"numbered_typo":{"n":0}}])"
                       : R"("query":{"numbered_typo":{"n":0}})";
    parseQueryRequest(std::format(R"({{{},"get_scores":true,"limit":20,"fields":["id"]}})", form),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(parallel);
    EXPECT_OK(req);
    std::map<std::string, float> out;
    const auto& hits = *req->docList();
    auto ids = std::get<api::ColStr>(hits.columns.at("id").kind).v;
    auto values = std::get<api::ColFloat>(hits.columns.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); ++i) out.emplace(ids[i], values[i]);
    return out;
  };
  for (bool filter : {false, true}) {
    auto refused = scores(2, 5, filter);
    EXPECT_EQ(3u, refused.size());
    EXPECT_EQ(refused, scores(2, 5, filter, true));
    auto kept = scores(2, 4, filter);
    EXPECT_EQ(15u, kept.size());
    EXPECT_EQ(kept, scores(2, 4, filter, true));
    EXPECT_EQ(kept, scores(1, 5, filter, true));
    EXPECT_EQ(kept, scores(1, 5, filter));
    EXPECT_EQ(refused, scores(2, 5, filter));
  }
}

TEST_F(TypoToleranceTest, completionBounds) {
  docs.resize(8 * DocsEnumMeta::L1_DOCS);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& body = docs[i].fields["body_w"].emplace_back();
    body.push_back({i < 24 || i + 1 == docs.size() ? "mess" : "messiah", 0});
    int32_t length = i < 24 ? 2 : i + 1 == docs.size() ? 1 : 18;
    for (int32_t n = 1; n < length; n++) body.push_back({"other", n});
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{.word = "mess", .unfinished = true}},
                  .fields = {{.name = "body_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto clear = scope_guard([] { numbered.clear(); });
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  SkipStatsScope stats;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"numbered_typo":{"n":0}},"limit":10,"count_limit":0,"fields":["id"]})",
                    req->rawRequest(), req->mr);
  req->collection("main").execute(-2);
  ASSERT_OK(req);
  ASSERT_EQ(10, req->docList()->row_count);
  auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
  EXPECT_EQ(std::to_string(docs.size() - 1), ids.front());
  EXPECT_LT(SkipStats::typoDocsScored, (int64_t)docs.size() / 2);
}

// A split is read in windows until the floor tells whether every match has the rare word. Here only
// a few have it. The best of the others come last, and what comes first scores almost as much.
TEST_F(TypoToleranceTest, bestSplitsWithoutTheRareWord) {
  constexpr size_t BEST = 10, RARE = 12000;
  docs.resize(5 * RARE);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& tokens = docs[i].fields["body_w"].emplace_back();
    auto add = [&](const char* word) { tokens.push_back({word, (int32_t)tokens.size()}); };
    if (i % 10 == 0) {
      if (i % RARE == 0) add("old");
      while (tokens.size() < 200) add("other");
    } else {
      add("blade");
      add("runner");
      if (i < docs.size() - BEST - 1) add("other");
    }
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"old", 0}, {"bladeru", 1, Oracle::Link::SPACE, false, true}}, .fields = {{.name = "body_w"}}, .omissions = 1};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto clear = scope_guard([] { numbered.clear(); });
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"numbered_typo":{"n":0,"threshold":1000,"max_missing":1}},"limit":10,"count_limit":0,"fields":["id"]})",
                    req->rawRequest(), req->mr);
  req->collection("main").execute(-2);
  ASSERT_OK(req);
  ASSERT_EQ((int64_t)BEST, req->docList()->row_count);
  size_t rare = 0;
  for (auto id : std::get<api::ColStr>(req->docList()->columns.at("id").kind).v) {
    size_t doc = std::stoul(std::string(id));
    if (doc % RARE == 0) rare++;
    else EXPECT_GE(doc, docs.size() - BEST - 1);
  }
  EXPECT_EQ(docs.size() / RARE, rare);
}

TEST_F(TypoToleranceTest, completionLengthBounds) {
  using Mode = MultiTermQuery::Weight::ScorerMode;
  auto& mode = MultiTermQuery::Weight::scorerModeForTests;
  SearchOverridesGuard guard(mode, NormsWriter::rawLayoutsForTests);
  NormsWriter::rawLayoutsForTests = true;
  docs.resize(8 * DocsEnumMeta::L1_DOCS);
  auto writeLength = [&](size_t doc, const char* field, int32_t length, bool matches) {
    auto& tokens = docs[doc].fields[field].emplace_back();
    tokens.push_back({matches ? "thane" : "other", 0});
    for (int32_t n = 1; n < length; n++) tokens.push_back({"other", n});
  };
  for (size_t i = 0; i < docs.size(); i++) {
    int32_t length = i < 18 ? 6 : 17 + (int32_t)(rng() % 12);
    if (i + 1 == docs.size()) length = 5;
    writeLength(i, "body_w", length, i < 18 || i + 1 == docs.size() || rng() % 8 != 0);
    if (i % 32 == 31) writeLength(i, "title_w", i + 65 == docs.size() ? 3 : 25, true);
  }
  indexDocs(4 * DocsEnumMeta::L1_DOCS);
  for (auto& segment : reader->segments()) {
    auto& postings = segment.postingsReader();
    ASSERT_TRUE(NormsReader(postings, *postings.fieldInfo("body_w")).isFlat());
    ASSERT_TRUE(NormsReader(postings, *postings.fieldInfo("title_w")).isSparse());
  }
  Oracle::Query q{.places = {{.word = "tha", .unfinished = true}},
                  .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  auto reference = rules();
  enum Fields { DENSE, MIXED, SPARSE };
  for (Fields fields : {DENSE, MIXED, SPARSE}) {
    // Also exercise sparse rank reads without dense candidates in the mask,
    // even when the few hits cannot yet pay for looking ahead.
    SearchOverridesGuard look(TypoQuery::lookAheadForTests);
    TypoQuery::lookAheadForTests = fields == SPARSE;
    q.fields.clear();
    if (fields != SPARSE) q.fields.push_back({.name = "body_w"});
    if (fields != DENSE) q.fields.push_back({.name = "title_w", .weight = 3});
    auto expected = Oracle(docs, q, reference).ranked();
    ASSERT_GE(expected.size(), 10u);
    Typed typed(q, reference);
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    for (Mode selected : {Mode::FORCE_EAGER, Mode::FORCE_WINDOWED}) {
      mode = selected;
      SCOPED_TRACE(std::format("fields={} mode={}", (int)fields, (int)mode));
      SkipStatsScope stats;
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(R"({"query":{"numbered_typo":{"n":0}},"limit":10,"count_limit":0,"fields":["id"],"get_scores":true})",
                        req->rawRequest(), req->mr);
      req->collection("main").execute(-2);
      ASSERT_OK(req);
      ASSERT_EQ(10, req->docList()->row_count);
      auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
      auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
      for (size_t i = 0; i < ids.size(); i++) {
        EXPECT_EQ(std::to_string(expected[i].doc), ids[i]);
        EXPECT_EQ(std::bit_cast<uint32_t>(expected[i].score), std::bit_cast<uint32_t>(scores[i]));
      }
      EXPECT_GT(SkipStats::typoDocsPassedOver, (int64_t)expected.size() / 2);
      EXPECT_LT(SkipStats::typoDocsScored, (int64_t)expected.size() / 2);
    }
  }
}

TEST_F(TypoToleranceTest, packedCompletionLengthBounds) {
  docs.resize(8 * DocsEnumMeta::L1_DOCS);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& body = docs[i].fields["body_w"].emplace_back();
    body.push_back({i % 8 ? "thane" : "other", 0});
    int32_t length = i < 32 ? 2 : 18;
    for (int32_t n = 1; n < length; n++) body.push_back({"other", n});
  }
  indexDocs(docs.size());
  auto& postings = reader->segments().front().postingsReader();
  ASSERT_TRUE(NormsReader(postings, *postings.fieldInfo("body_w")).isPackedByDoc());
  Oracle::Query q{.places = {{.word = "tha", .unfinished = true}},
                  .fields = {{.name = "body_w"}}, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto clear = scope_guard([] { numbered.clear(); });
  SkipStatsScope stats;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"numbered_typo":{"n":0}},"limit":10,"count_limit":0,"fields":["id"]})",
                    req->rawRequest(), req->mr);
  req->collection("main").execute(-2);
  ASSERT_OK(req);
  EXPECT_EQ(10, req->docList()->row_count);
  EXPECT_LT(SkipStats::typoDocsScored, (int64_t)docs.size() / 8) << SkipStats::typoDocsScored;
}

TEST_F(TypoToleranceTest, thousands) {
  auto add = [&](std::initializer_list<const char*> words) {
    auto& tokens = docs.emplace_back().fields["body_w"].emplace_back();
    for (auto word : words) tokens.push_back({word, (int32_t)tokens.size()});
  };
  add({"20,000", "leagues"});
  add({"20000", "leagues"});
  add({"20", "000", "leagues"});
  add({"1,001", "nights"});
  add({"10,000", "bc"});
  add({"1,000,000", "stars"});
  add({"3,5", "apples"});
  add({"1,2,3", "apples"});
  add({"1234,567", "apples"});
  indexDocs(3);
  for (const Oracle::Query& query : {
           Oracle::Query{.places = {{"20000"}, {"leagues"}}},
           Oracle::Query{.places = {{"20,000"}, {"leagues"}}},
           Oracle::Query{.places = {{"20"}, {"000"}, {"leagues"}}},
           Oracle::Query{.places = {{"1001"}, {"nights"}}},
           Oracle::Query{.places = {{"10"}, {"000"}, {"bc"}}},
           Oracle::Query{.places = {{"1000000"}, {"stars"}}},
           Oracle::Query{.places = {{"35"}, {"apples"}}},
           Oracle::Query{.places = {{"123"}, {"apples"}}},
           Oracle::Query{.places = {{"1234567"}, {"apples"}}},
       }) {
    auto q = query;
    for (size_t i = 0; i < q.places.size(); i++) q.places[i].position = (int32_t)i;
    q.fields = {{.name = "body_w"}};
    q.loosest = Oracle::Reading::SPACING;
    checkScorers(q);
  }
}

TEST_F(TypoToleranceTest, scorers) {
  SkipStatsScope stats;
  for (int round = 0; round < 10; round++) {
    bool longQueries = round % 4 == 2;  // few documents, as the reference tries every path
    bool farApart = round >= 8;
    size_t perSegment = longQueries ? 30 : round % 4 == 3 ? 6000 : 40 + rng() % 300;  // also more than a window
    if (farApart) indexFarApart();
    else indexRandom(perSegment > 1000 ? 1 : 1 + rng() % 3, perSegment);
    for (int i = 0; i < (farApart || perSegment > 1000 ? 6 : 16); i++) {
      auto q = randomQuery(longQueries ? 6 + rng() % 2 : 1 + rng() % 5);
      q.tie = rng() % 2 ? 0.0f : 0.3f;
      if (longQueries && q.minMatch > 0) q.minMatch = (int32_t)(q.places.size() - rng() % 3);
      if (rng() % 2) randomFactors(q);
      SCOPED_TRACE(std::format("round {} query {}: {}", round, i, describe(q)));
      checkScorers(q);
      if (HasFailure()) return;
    }
    // In two pieces, a word that many documents have: random queries may join few.
    std::u32string whole = words->frequent();
    checkScorers({.places = {{una::utf32to8(whole.substr(0, 1)), 0}, {una::utf32to8(whole.substr(1)), 1}},
                  .fields = {{.name = "body_w"}}});
    if (HasFailure()) return;
  }
  EXPECT_GT(matched, 1000u);
  EXPECT_GT(corrected, 25u);
  EXPECT_GT(joined, 50u);
  EXPECT_GT(lacking, 25u);
  EXPECT_GT(counted, 100u);
  // Not every document is looked up again for what a further reading allows.
  auto& lookedUp = SkipStats::typoDocsByReading;
  EXPECT_GT(lookedUp[(int)Reading::CORRECTED], 0);
  EXPECT_GT(lookedUp[(int)Reading::TYPED], lookedUp[(int)Reading::CORRECTED]);
}

// What a query with several lists of words requires: both of two, some of three, and not
// a last one. A word that only ranks says nothing.
TEST_F(TypoToleranceTest, countsOfParts) {
  indexRandom(3, 200);
  for (int i = 0; i < 20; i++) {
    std::deque<Oracle::Query> queries;
    std::deque<Oracle> oracles;
    std::deque<Typed> typed;
    std::deque<TypoQuery> parts;
    for (size_t n = 0; n < 7; n++) {
      auto& q = queries.emplace_back(randomQuery(1 + rng() % 2));
      q.minMatch = q.omissions = 0;
      if (n == 0) q.omissions = 1;
      oracles.emplace_back(docs, q, rules());
      parts.emplace_back(typed.emplace_back(q, rules()).words, 0.0f, 0, q.omissions);
    }
    auto list = [&](size_t from, size_t to) {
      std::vector<Query*> out;
      for (size_t n = from; n < to; n++) out.push_back(&parts[n]);
      return out;
    };
    auto any = list(2, 5), without = list(5, 6), ranks = list(6, 7);
    int32_t atLeast = 1 + (int32_t)(rng() % 2);
    BooleanQuery some({}, any, {}, {}, atLeast);
    std::vector<Query*> all{&parts[0], &some};
    std::vector<Query*> filter{&parts[1]};
    BooleanQuery whole(all, ranks, without, filter);
    MemPool pool;
    Query::Context context(pool, *reader);
    int64_t places = (int64_t)(queries[0].places.size() + queries[1].places.size());
    std::vector<int64_t> each;
    for (size_t n = 2; n < 5; n++) each.push_back((int64_t)queries[n].places.size());
    std::ranges::sort(each);
    for (int32_t n = 0; n < atLeast; n++) places += each[(size_t)n];
    checkCounts(context, TypedPart::of(pool, whole), places, [&](int32_t doc) -> std::optional<Oracle::Count> {
      std::vector<Oracle::Count> costs;
      for (size_t n = 2; n < 5; n++) if (auto count = oracles[n].counts(doc)) costs.push_back(*count);
      auto first = oracles[0].counts(doc), second = oracles[1].counts(doc);
      if (!first || !second || oracles[5].counts(doc) || costs.size() < (size_t)atLeast) return {};
      std::ranges::sort(costs);
      costs.resize((size_t)atLeast);
      costs.insert(costs.end(), {*first, *second});
      Oracle::Count sum;
      for (const auto& c : costs) {
        sum.missing += c.missing;
        sum.typos += c.typos;
        sum.spacing += c.spacing;
      }
      return sum;
    });
    ASSERT_FALSE(HasFailure());
  }
  EXPECT_GT(counted, 10u);
}

// Half of many words, of which the documents have a few more or less.
TEST_F(TypoToleranceTest, manyPlaces) {
  constexpr size_t PLACES = 40;
  Oracle::Query q{.fields = {{.name = "body_w"}}, .minMatch = PLACES / 2};
  std::vector<size_t> order;
  for (size_t p = 0; p < PLACES; p++) {
    std::string word;
    while (word.size() < 6) word += (char)('a' + rng() % 26);
    q.places.push_back({word, (int32_t)p});
    order.push_back(p);
  }
  for (int i = 0; i < 90; i++) {
    std::vector<std::string> text;
    std::vector<bool> used(PLACES + 1);
    used[PLACES] = true;
    std::ranges::shuffle(order, rng);
    size_t wanted = 17 + rng() % 6;
    for (size_t p : order) {
      if (used[p] || wanted == 0) continue;
      std::string word = q.places[p].word;
      used[p] = true;
      wanted--;
      if (rng() % 4 == 0 && !used[p + 1] && wanted > 0) {
        // The first of two may be there alone too, and be worth more than both.
        for (size_t n = rng() % 2 * 4; n > 0; n--) text.push_back(word);
        word += q.places[p + 1].word;
        used[p + 1] = true;
        wanted--;
      } else if (rng() % 6 == 0) {
        word.erase(2, 1);
      }
      text.push_back(word);
    }
    auto& value = docs.emplace_back().fields["body_w"].emplace_back();
    for (auto& word : text) value.push_back({word, (int32_t)value.size()});
  }
  indexDocs(45);
  checkScorers(q);
  EXPECT_GT(matched, 10u);
}

// The query alone and in every place of a boolean query: hits, counts, facets
// and sorts, in one thread and several, without cached sets and with them.
TEST_F(TypoToleranceTest, requests) {
  helper.getIndexWriter()->snapshots.readers.filterCache =
      std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 2});
  for (int round = 0; round < 5; round++) {
    bool large = round == 4;  // more than a window
    indexRandom(large ? 2 : 1 + (size_t)round, large ? 6000 : 120);
    for (int i = 0; i < (large ? 3 : 8); i++) {
      auto q = randomQuery(1 + rng() % 4);
      q.omissions = 0;
      Oracle oracle(docs, q, rules());
      Typed typed(q, rules());
      typed.words.rules.splitSample = 1 << 20;  // as in checkScorers
      TypoQuery query(typed.words, q.tie, q.minMatch, q.omissions);
      numbered.push_back(&query);
      std::vector<std::optional<Oracle::Match>> matches;
      for (size_t doc = 0; doc < docs.size(); doc++) matches.push_back(oracle.match((int32_t)doc));
      std::string typo = std::format(R"({{"numbered_typo":{{"n":{}}}}})", numbered.size() - 1);

      auto inX = [](size_t doc) { return doc % 3 == 0; };  // see indexDocs
      auto countsOf = [&](size_t doc) {
        return oracle.counts((int32_t)doc).value_or(Oracle::Count{.missing = query.requiredPlaces()});
      };
      using Score = std::function<std::optional<float>(size_t, const std::optional<Oracle::Match>&)>;
      auto matched = [](const auto& m) { return m ? std::optional(m->score) : std::nullopt; };
      // A required *:* does not score.
      std::pair<std::string, Score> forms[] = {
        {typo, [&](size_t, const auto& m) { return matched(m); }},
        {std::format(R"({{"boolean":{{"required":[{}],"filter":["cat_s:x"]}}}})", typo),
         [&](size_t doc, const auto& m) { return inX(doc) ? matched(m) : std::nullopt; }},
        {std::format(R"({{"boolean":{{"optional":[{},{{"constant_score":{{"query":"cat_s:x","score":1.5}}}}]}}}})", typo),
         [&](size_t doc, const auto& m) {
           return m || inX(doc) ? std::optional((m ? m->score : 0.0f) + (inX(doc) ? 1.5f : 0.0f)) : std::nullopt;
         }},
        {std::format(R"({{"boolean":{{"required":["*:*"],"prohibited":[{}]}}}})", typo),
         [&](size_t, const auto& m) { return m ? std::nullopt : std::optional(0.0f); }},
        {std::format(R"({{"boolean":{{"required":["*:*"],"filter":[{},"cat_s:x"]}}}})", typo),
         [&](size_t doc, const auto& m) { return m && inX(doc) ? std::optional(0.0f) : std::nullopt; }},
      };
      for (const auto& [json, score] : forms) {
        bool counted = &json <= &forms[2].first;  // the query is in a place that says something about the hits
        std::vector<std::pair<float, size_t>> expected;  // by score, then document
        std::map<std::string, int64_t> categories;
        for (size_t doc = 0; doc < docs.size(); doc++) {
          if (docs[doc].deleted) continue;
          if (auto s = score(doc, matches[doc])) {
            expected.push_back({-*s, doc});
            categories[inX(doc) ? "x" : "y"]++;
          }
        }
        std::ranges::sort(expected);
        for (int repeat = 0; repeat < 4; repeat++) {
          bool byField = repeat == 3;
          if (byField) {
            std::ranges::sort(expected, {}, [&](const auto& e) {
              auto count = counted ? countsOf(e.second) : Oracle::Count{};
              return std::tuple(count.missing, count.typos, inX(e.second), e.second);
            });
          }
          SCOPED_TRACE(std::format("round {} query {} repeat {}: {}", round, i, repeat, json));
          int limit = repeat ? 10 : 100;  // one response
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(
              R"({{"query":{},"limit":{},{}"count_limit":-1,"get_scores":true,"fields":["id"{}],
                  "ops":{{"cats":{{"field_facet":{{"field":"cat_s"}}}}}}}})", json, limit,
              byField ? R"("sort":"cat_s desc",)" : "", counted ? R"(,"_missing_","_typos_","_spacing_")" : ""), req->rawRequest(), req->mr);
          req->collection("main").execute(repeat % 2 == 0);
          ASSERT_OK(req);
          EXPECT_EQ((int64_t)expected.size(), req->getMatchCount());
          const auto& hits = *req->docList();
          if (!expected.empty()) {  // no facet otherwise
            EXPECT_EQ(categories, counts(*hits.ops.at("cats")->facetResult()));
          }
          ASSERT_EQ(std::min(expected.size(), (size_t)limit), (size_t)hits.row_count);
          if (hits.row_count == 0) continue;
          auto ids = std::get<api::ColStr>(hits.columns.at("id").kind).v;
          auto scores = std::get<api::ColFloat>(hits.columns.at("_score_").kind).v;
          for (size_t h = 0; h < ids.size(); h++) {
            auto [score, doc] = expected[h];
            const auto& m = matches[doc];
            EXPECT_EQ(-score, scores[h]) << h << " " << (m ? describe(*m) : "");
            ASSERT_EQ(std::to_string(doc), ids[h]) << h << " " << (m ? describe(*m) : "");
            if (counted) {
              EXPECT_EQ(countsOf(doc), countOf(hits, h)) << h;
            }
          }
        }
        if (!counted) continue;
        std::ranges::sort(expected, {}, [&](const auto& e) { return std::tuple(countsOf(e.second), inX(e.second), e.second); });
        for (int repeat = 0; repeat < 3; repeat++) {
          SCOPED_TRACE(std::format("round {} query {} repeat {} by its keys: {}", round, i, repeat, json));
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{},"limit":20,"fields":["id"],"sort":["_typos_","_spacing_","cat_s desc"]}})", json),
                            req->rawRequest(), req->mr);
          req->collection("main").execute(repeat % 2 == 0);
          ASSERT_OK(req);
          auto rows = req->getDocs();
          ASSERT_EQ(std::min<size_t>(expected.size(), 20), rows.size());
          for (size_t h = 0; h < rows.size(); h++) {
            ASSERT_EQ(std::to_string(expected[h].second), std::get<std::string>(*find(rows[h], "id"))) << h;
          }
        }
      }
    }
    numbered.clear();
  }
}

TEST_F(TypoToleranceTest, randomSynonymPaths) {
  constexpr std::string_view vocabulary[]{"couch", "sofa", "bench", "desk", "lamp", "seat", "stand", "chair", "x", "y"};
  auto word = [&] { return std::string(vocabulary[rng() % std::size(vocabulary)]); };
  struct Pattern {
    std::string text;
    Oracle::Value value;
  };
  std::array<Pattern, 12> patterns;
  for (size_t i = 0; i < patterns.size(); ++i) {
    auto& [text, value] = patterns[i];
    if (i % 3 == 0) text = "the ";
    int32_t position = 0;
    for (size_t n = 0; n < i / 2 + 1; ++n) {
      if (n > 0) {
        bool gap = i % 2 && (n == 1 || rng() % 3 == 0);
        text += gap ? " of " : " ";
        position += gap;
      }
      value.push_back({word(), position++});
      text += value.back().text;
    }
    if (i % 4 == 0) text += " of";
  }
  docs.resize(3300);
  for (auto& doc : docs) {
    doc.deleted = rng() % 13 == 0;
    for (auto field : {"title_w", "body_w"}) {
      if (rng() % 7 == 0) continue;
      auto& values = doc.fields[field];
      for (size_t n = 1 + rng() % 2; n > 0; --n) {
        auto& value = values.emplace_back();
        if (rng() % 2 == 0) {
          value = patterns[rng() % patterns.size()].value;
          if (rng() % 5 == 0) std::swap(value.front().text, value.back().text);
          if (rng() % 5 == 0) {
            for (size_t i = 0; i < value.size(); ++i) value[i].position = (int32_t)i;
          }
        }
        for (size_t k = 1 + rng() % 4; k > 0; --k) {
          value.push_back({word(), value.empty() ? 0 : value.back().position + 1});
        }
      }
    }
  }
  ASSERT_NO_FATAL_FAILURE(indexProximityScorers(1100));
  // indexDocs supplies this STRING field independently of the text values.
  for (size_t d = 0; d < docs.size(); ++d) docs[d].fields["cat_s"] = {{{d % 3 == 0 ? "x" : "y", 0}}};
  SearchOverridesGuard guard(TypoQuery::checkDropsForTests);
  TypoQuery::checkDropsForTests = true;
  auto jsonList = [](const std::vector<std::string>& sides) {
    std::string json = "[";
    for (const auto& side : sides) {
      if (json.size() > 1) json += ',';
      json += std::format("\"{}\"", side);
    }
    return json + ']';
  };
  auto rulesJson = [&](std::span<const Oracle::SynonymEntry> entries, std::string json = "[") {
    for (const auto& entry : entries) {
      if (json.size() > 1) json += ',';
      if (entry.to.empty()) json += jsonList(entry.from);
      else json += std::format(R"({{"from":{},"to":{},"weight":{}}})",
                               jsonList(entry.from), jsonList(entry.to), entry.weight);
    }
    return json + ']';
  };
  for (bool cache : {false, true}) {
    setFilterCache(cache ? FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1}
                         : FilterCacheConfig{.maxBytes = 0});
    for (int trial = 0; trial < 6; ++trial) {
      bool caret = trial % 2 == 0;
      bool proximity = trial % 3 != 0;
      bool bodySynonyms = trial % 2 != 0;
      bool values = trial % 3 == 2;
      Oracle::Query q{.fields = {{.name = "title_w", .synonymStops = {"the", "of"}},
                                {.name = "body_w", .synonyms = bodySynonyms, .synonymStops = {"the", "of"}}},
                      .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
      if (values) q.fields.push_back({.name = "cat_s", .value = true, .positions = false});
      q.factors.synonyms = 0.75f;
      if (proximity) proximityFields(q);
      std::string text;
      for (int32_t n = 1 + (int32_t)(rng() % 4); (int32_t)q.places.size() < n;) {
        auto& p = q.places.emplace_back(Oracle::Place{.word = word(), .position = (int32_t)q.places.size()});
        if (!text.empty()) text += ' ';
        text += p.word;
      }
      q.places.back().unfinished = caret;
      std::array<std::vector<Oracle::SynonymEntry>, 2> entries;
      for (size_t choice = 0; choice < entries.size(); ++choice) {
        auto& set = entries[choice];
        for (size_t i = 0; i < 4; ++i) {
          size_t start = rng() % q.places.size();
          size_t sourceWords = std::min(q.places.size() - start, 1 + (size_t)(rng() % 3));
          std::string source = q.places[start].word;
          for (size_t p = 1; p < sourceWords; ++p) source += " " + q.places[start + p].word;
          auto target = i == 0 ? patterns[(size_t)trial * 2 + choice].text
                               : patterns[rng() % patterns.size()].text;
          if (i == 0) set.push_back({{source, target}});
          else set.push_back({{source}, {target, word()}, (double)i * 0.25});
        }
        set.push_back(set.back());
        set.back().weight = 1.0;
      }
      std::pmr::monotonic_buffer_resource arena;
      api::SchemaDef schema;
      ASSERT_TRUE(api::read_json(schema, std::format(R"({{"synonyms":{{"a0":{},"a1":{},"b0":{},"b1":{}}}}})",
          rulesJson(std::span(entries[0]).first(1)), rulesJson(std::span(entries[1]).first(1)),
          rulesJson(std::span(entries[0]).subspan(1, 2)), rulesJson(std::span(entries[1]).subspan(1, 2))), arena));
      helper.collection().updateSchema(schema, api::SchemaRequest_::Mode::SET);
      std::array<std::vector<std::pair<int32_t, float>>, 2> ranked;
      for (size_t i = 0; i < entries.size(); ++i) {
        q.synonyms = entries[i];
        Oracle oracle(docs, q);
        for (const auto& match : oracle.ranked()) ranked[i].emplace_back(match.doc, match.score);
      }
      for (size_t repeat = 0; repeat < 6; ++repeat) {
        size_t choice = repeat % 2;
        std::string rules = repeat < 2 ? rulesJson(entries[choice]) : rulesJson(std::span(entries[choice]).subspan(3),
            std::format(R"(["a{}","b{}")", choice, choice));
        std::string instant = std::format(R"({{"instant_query":{{"q":"{}","fields":["title_w^1",
          {{"field":"body_w","weight":1,"synonyms":{}}}{}],"typos":false,"spacing":false,"relax":false,
          "prefix":{},"proximity":{},"factors":{{"synonyms":0.75}},"synonyms":{}}}}})",
          text, bodySynonyms, values ? R"(,"cat_s^1")" : "", caret, proximity, rules);
        SCOPED_TRACE(instant);
        const auto& expected = ranked[choice];
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(std::format(R"({{"query":{},"limit":15,"count_limit":-1,"get_scores":true,
          "fields":["id","_missing_","_typos_","_spacing_"]}})", instant), req->rawRequest(), req->mr);
        req->collection("main").execute(repeat % 2 == 0);
        ASSERT_OK(req);
        ASSERT_EQ((int64_t)expected.size(), req->getMatchCount());
        const auto& hits = *req->docList();
        ASSERT_EQ(std::min<size_t>(15, expected.size()), (size_t)hits.row_count);
        if (hits.row_count != 0) {
          auto ids = std::get<api::ColStr>(hits.columns.at("id").kind).v;
          auto scores = std::get<api::ColFloat>(hits.columns.at("_score_").kind).v;
          for (size_t h = 0; h < ids.size(); ++h) {
            EXPECT_EQ(std::to_string(expected[h].first), ids[h]);
            EXPECT_FLOAT_EQ(expected[h].second, scores[h]);
            EXPECT_EQ(Oracle::Count{}, countOf(hits, h));
          }
        }
        auto filter = localReq(helper.getSearchEngine());
        parseQueryRequest(std::format(R"({{"query":"*:*","filter":[{}],"limit":1,"count_limit":-1}})", instant),
                          filter->rawRequest(), filter->mr);
        filter->collection("main").execute(false);
        ASSERT_OK(filter);
        EXPECT_EQ((int64_t)expected.size(), filter->getMatchCount());
      }
    }
  }
}

TEST_F(TypoToleranceTest, unusedSynonymTargetsAndUnknownSets) {
  docs = {{.fields = {{"title_w", {{{"couch", 0}}}}}}};
  indexProximityScorers(1);
  auto query = [&](std::string_view rules) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"couch","fields":["title_w"],
      "synonyms":{}}}}},"count_limit":-1}})", rules), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    return req;
  };
  for (auto target : {"word word word word", "state of art"}) {
    auto req = query(std::format(R"([{{"from":"couch","to":"{}"}}])", target));
    ASSERT_OK(req);
    EXPECT_EQ(1, req->getMatchCount());
  }
  auto unknown = query(R"(["furniture"])");
  EXPECT_FALSE(unknown->ok());
  EXPECT_TRUE(unknown->errorMsg().contains("instant_query: unknown synonym set 'furniture'"));
  ASSERT_OK(query("[]"));
}

TEST_F(TypoToleranceTest, synonymPhrasesKeepTheirGapAndLinkFromTheirEnds) {
  auto add = [&](std::initializer_list<Oracle::Token> words) {
    docs.push_back({.fields = {{"title_w", {Oracle::Value(words)}}}});
  };
  add({{"usa", 0}, {"map", 1}});
  add({{"united", 0}, {"states", 1}, {"america", 3}, {"map", 4}});
  add({{"u.s.a.", 0}, {"map", 1}});
  add({{"united", 0}, {"states", 1}, {"america", 2}, {"map", 3}});
  add({{"states", 0}, {"united", 1}, {"america", 3}, {"map", 4}});
  add({{"united", 0}, {"states", 1}, {"america", 3}, {"desk", 4}, {"lamp", 5}, {"chair", 6}});
  add({{"usa", 0}});
  add({{"united", 0}, {"states", 1}, {"america", 3}, {"map", 5}});
  ASSERT_NO_FATAL_FAILURE(indexProximityScorers(2));
  SearchOverridesGuard guard(TypoQuery::checkDropsForTests, ClosenessSource::routeForTests);
  TypoQuery::checkDropsForTests = true;
  auto run = [&](std::string_view text, bool prefix, bool repairs,
                 std::string_view entries = R"([["usa","united states of america","u.s.a."]])") {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title_w"],
      "prefix":{},"proximity":true,"typos":{},"spacing":{},"relax":false,
      "synonyms":{}}}}},
      "count_limit":-1,"limit":10,"get_scores":true,"fields":["id"]}})", text, prefix, repairs, repairs, entries),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    return req;
  };
  for (auto route : {ClosenessSource::Route::CURSORS, ClosenessSource::Route::ROWS}) {
    ClosenessSource::routeForTests = route;
    for (bool prefix : {false, true}) {
      for (auto text : {"usa", "u.s.a.", "united states of america", "usa map"}) {
        SCOPED_TRACE(text);
        auto req = run(text, prefix, false);
        ASSERT_OK(req);
        auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
        for (auto id : {"0", "1", "2"}) EXPECT_TRUE(std::ranges::contains(ids, id));
        if (std::string_view(text) != "united states of america") {
          EXPECT_FALSE(std::ranges::contains(ids, std::string_view("3")));
          EXPECT_FALSE(std::ranges::contains(ids, std::string_view("4")));
        }
        if (std::string_view(text) == "usa map") {
          EXPECT_EQ(4, req->getMatchCount());
          auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
          auto adjacent = std::ranges::find(ids, std::string_view("1")), separated = std::ranges::find(ids, std::string_view("7"));
          ASSERT_NE(ids.end(), adjacent);
          ASSERT_NE(ids.end(), separated);
          EXPECT_GT(scores[(size_t)(adjacent - ids.begin())], scores[(size_t)(separated - ids.begin())]);
        }
      }
    }
  }
  auto mixed = run("usa desklamp chiar", false, true);
  ASSERT_OK(mixed);
  ASSERT_EQ(1, mixed->getMatchCount());
  EXPECT_EQ("5", std::get<api::ColStr>(mixed->docList()->columns.at("id").kind).v.front());

  auto bothGaps = run("usa map", false, false, R"([{"from":"usa","to":["united states america","united states of america"]}])");
  ASSERT_OK(bothGaps);
  auto ids = std::get<api::ColStr>(bothGaps->docList()->columns.at("id").kind).v;
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("1")));
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("3")));
  EXPECT_FALSE(std::ranges::contains(ids, std::string_view("4")));
}

TEST_F(TypoToleranceTest, synonymPhraseAcrossValuesEarnsNoCloseness) {
  std::string phrase = "new";
  for (int i = 0; i < TextPosition::GAP; ++i) phrase += " of";
  phrase += " york";
  ASSERT_NO_FATAL_FAILURE(proximitySchema());
  auto across = flatdoc("id", "across");
  across.push_back({"title_w", std::vector<std::string>{"new", "york map"}});
  auto within = flatdoc("id", "within");
  within.push_back({"title_w", std::vector<std::string>{phrase + " map"}});
  ASSERT_TRUE(helper.indexAll({across, within}, UpdateMessage::COMMIT).success);

  auto& cache = luxirNode->getWordRows();
  auto restore = scope_guard([&, limit = cache.limit()] { cache.setMaxBytes(limit); });
  cache.setMaxBytes(8 << 20);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto* tables = reader->wordRows();
  tables->prime(reader->path(), "title_w");
  tables->opened(*reader);
  cache.waitIdle();

  auto run = [&](std::string_view proximity) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"metro map","fields":["title_w"],
        "prefix":false,"typos":false,"spacing":false,"relax":false,"proximity":{},
        "synonyms":[{{"from":"metro","to":"{}"}}]}}}},
        "count_limit":-1,"get_scores":true,"sort":"id asc","fields":["id"]}})", proximity, phrase),
        req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    return req;
  };
  auto base = run("false");
  ASSERT_OK(base);
  ASSERT_EQ(2, base->getMatchCount());
  auto baseScores = std::get<api::ColFloat>(base->docList()->columns.at("_score_").kind).v;
  SearchOverridesGuard guard(ClosenessSource::routeForTests);
  for (auto route : {ClosenessSource::Route::CURSORS, ClosenessSource::Route::ROWS}) {
    ClosenessSource::routeForTests = route;
    auto before = cache.stats().lookupsWith;
    auto req = run(R"({"start":0,"whole":0})");
    ASSERT_OK(req);
    ASSERT_EQ(2, req->getMatchCount());
    auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    EXPECT_FLOAT_EQ(baseScores[0], scores[0]);
    EXPECT_GT(scores[1], baseScores[1]);
    if (route == ClosenessSource::Route::ROWS) {
      EXPECT_GT(cache.stats().lookupsWith, before);
    }
  }
}

TEST_F(TypoToleranceTest, longSynonymTargetsInTextAndValues) {
  LuxirConfig config;
  config.search.multiterm_max_terms_examined = 1;
  LuxirNode node(config);
  CollectionHelper limited(node, "limited");
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "positioned":"text", "literal":"string", "unpositioned":{"type":"text","index_options":"freqs","endpos":false}
  }})", arena));
  limited.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  ASSERT_TRUE(limited.indexAll({flatdoc("id", "pos", "positioned", "united states of america"),
                                flatdoc("id", "value", "literal", "united states of america"),
                                flatdoc("id", "no_pos", "unpositioned", "united states of america")},
                              UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(TypoQuery::checkDropsForTests);
  TypoQuery::checkDropsForTests = true;
  auto req = localReq(limited.getSearchEngine());
  parseQueryRequest(R"({"query":{"instant_query":{"q":"usa","fields":["positioned","literal","unpositioned"],
    "prefix":false,"typos":false,"spacing":false,"proximity":false,"synonyms":[["usa","united states of america"]]}},
    "count_limit":-1,"fields":["id"]})", req->rawRequest(), req->mr);
  req->collection("limited").execute(false);
  ASSERT_OK(req);
  ASSERT_EQ(2, req->getMatchCount());
  auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("pos")));
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("value")));
}

TEST_F(TypoToleranceTest, synonymPresenceProtectsAnOccurrenceOnWarmCaches) {
  docs = {{.fields = {{"title_w", {{{"settle", 0}}}}}},
          {.fields = {{"title_w", {{{"sofa", 0}}}}}},
          {.fields = {{"title_w", {{{"seat", 0}}}}}}};
  indexProximityScorers(1);
  setFilterCache({.minSegmentDocs = 0, .admissionThreshold = 1});
  SearchOverridesGuard guard(TypoQuery::checkDropsForTests);
  TypoQuery::checkDropsForTests = true;
  for (auto [rules, id] : {std::pair(R"([])", "0"), {R"([["settee","sofa"]])", "1"},
                          {R"([{"from":"settee","to":"seat"}])", "2"}, {R"([])", "0"},
                          {R"([["settee","sofa"]])", "1"}, {R"([{"from":"settee","to":"nowhere"}])", "0"}}) {
    SCOPED_TRACE(rules);
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"settee","fields":["title_w"],
      "prefix":false,"proximity":false,"relax":false,"synonyms":{}}}}},"count_limit":-1,"fields":["id"]}})", rules),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    ASSERT_OK(req);
    ASSERT_EQ(1, req->getMatchCount());
    const auto& ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(id, ids.front());
  }
}

TEST_F(TypoToleranceTest, unsampledSynonymPhraseDoesNotProtectAcrossReadings) {
  constexpr size_t block = Postings::DOCS_BLOCK_SIZE;
  // With 24 blocks and 16 sample parts, block 0 is read and block 1 is skipped.
  docs.resize(24 * block);
  for (auto& doc : docs) doc.fields["title_w"] = {{{"red", 0}, {"near", 1}, {"blue", 2}}};
  docs[0].fields["title_w"] = docs[block].fields["title_w"] = {{{"red", 0}, {"blue", 1}}};
  docs[0].deleted = true;
  docs.back().fields["title_w"].front().push_back({"settle", 3});
  ASSERT_NO_FATAL_FAILURE(indexUncached(docs.size()));

  const std::array places{TypedWords::Place{}};
  const std::array fields{TypedWords::Field{"title_w"}};
  const std::array words{TypedWords::Word{"settee"}};
  const std::string_view source[]{"settee"}, phrase[]{"red", "blue"};
  const std::array enabled{true};
  const std::array targets{TypedSynonym{0, 0, 1, source, phrase, {}, 1.0, "inline entry 1"}};
  const TypedSynonyms synonyms{1, enabled, targets};
  const TypedWords typed{.places = places, .fields = fields, .words = words,
                         .rules = {.splitSample = 16 * block, .loosest = Reading::CORRECTED}, .synonyms = &synonyms};
  SpellingSteps steps(*reader);
  std::vector<std::string> notes;
  for (int step = 0; step < 2; ++step) {
    const auto& result = steps.next(typed, true, &notes);
    ASSERT_EQ(1u, result.synonyms.size());
    EXPECT_EQ(Spelling::Presence::UNSEEN, result.synonyms.front().spelling.in(0));
    EXPECT_TRUE(std::ranges::any_of(result.edges.front().spellings, [](const Spelling& spelling) {
      return spelling.term == "settle" && spelling.kind == Spelling::Kind::CORRECTION && spelling.from == Reading::TYPED;
    }));
  }
  EXPECT_TRUE(std::ranges::any_of(notes, [](const auto& note) {
    return note.contains("'red blue' (not seen in the sample: the typed word may still be corrected)");
  }));
}

TEST_F(TypoToleranceTest, synonymSourceCrossesAnalyzedGapsOnly) {
  ASSERT_NO_FATAL_FAILURE(proximitySchema());
  ASSERT_TRUE(helper.index(flatdoc("id", "1", "title_w", "design", "literal_w", "of"), UpdateMessage::COMMIT).success);
  for (auto fields : {R"(["title_w"])", R"(["title_w",{"field":"literal_w","synonyms":false}])"}) {
    for (auto [words, count] : {std::pair{"state of art", 1}, {"state -other of art", 0}}) {
      SCOPED_TRACE(fields);
      SCOPED_TRACE(words);
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":{},
        "prefix":false,"typos":false,"spacing":false,"proximity":false,"relax":false,
        "synonyms":[{{"from":"state of art","to":"design"}}]}}}},"count_limit":-1}})", words, fields),
                        req->rawRequest(), req->mr);
      req->collection("main").execute(false);
      ASSERT_OK(req);
      EXPECT_EQ(count, req->getMatchCount());
    }
  }
}

namespace {

struct Hit {
  size_t doc;
  float score;
  int32_t lacks;
  bool guarded = false;  // was in the list in its first step
  Oracle::Count count = {};
};

// What a list is sorted by, less first.
using SortKeys = std::function<std::array<double, 3>(const Hit&)>;

// By score those that have all words come first, as far as the last guarded one.
void rank(std::vector<Hit>& hits, const SortKeys& keys) {
  if (keys) {
    std::ranges::sort(hits, {}, [&](const Hit& hit) { return std::pair(keys(hit), hit.doc); });
    return;
  }
  auto less = [](const Hit& a, const Hit& b) { return a.score > b.score || (a.score == b.score && a.doc < b.doc); };
  std::ranges::sort(hits, less);
  auto others = std::ranges::stable_partition(hits, [](const Hit& hit) { return hit.lacks == 0; });
  auto line = std::ranges::find_last(hits.begin(), others.begin(), true, &Hit::guarded).begin();
  std::sort(line == others.begin() ? hits.begin() : line + 1, hits.end(), less);
}

} // namespace

TEST_F(TypoToleranceTest, completionLists) {
  constexpr auto text = std::to_array({"dune", "dunes", "mess", "messiah", "messenger", "green", "red", "other"});
  constexpr auto value = std::to_array({"AB-12", "AB-123", "AB-124", "dune", "green", "messiah"});
  docs.resize(3 * 180);
  for (auto& doc : docs) {
    doc.deleted = rng() % 9 == 0;
    for (auto field : {"body_w", "title_w"}) {
      auto& tokens = doc.fields[field].emplace_back();
      for (size_t n = 1 + rng() % 4; n != 0; n--) tokens.push_back({text[rng() % text.size()], (int32_t)tokens.size()});
    }
    doc.fields["tag_s"] = {{{value[rng() % value.size()], 0}}};
  }
  indexDocs(180);
  auto reference = rules();
  for (int i = 0; i < 48; i++) {
    Oracle::Query q{.places = {{"dune", 0}, {"mess", 1}, {"green", 2}},
                    .fields = {{.name = "body_w"}, {.name = "title_w", .weight = 1.7f},
                               {.name = "tag_s", .weight = 0.7f, .value = true}},
                    .tie = 0.15f, .loosest = Oracle::Reading::TYPED, .replaceMissing = false};
    size_t caret = 1 + rng() % 2;
    q.places[caret].word = i % 3 == 0 ? "AB-12" : i % 3 == 1 ? "mess" : "gr";
    q.places[caret].needed = q.places[caret].unfinished = true;
    bool filtered = rng() % 2 != 0;
    int32_t limit = (int32_t)(rng() % 11);
    int64_t below = i % 2 == 0 ? 1 : (int64_t)docs.size() + 1;
    auto page = [&](int32_t missing) {
      q.omissions = missing;
      auto hits = Oracle(docs, q, reference).ranked();
      if (filtered) std::erase_if(hits, [](const Oracle::Match& hit) { return hit.doc % 3 == 0; });
      return hits;
    };
    auto hits = page(0);
    if ((int64_t)hits.size() < below) hits = page(1);
    SCOPED_TRACE(std::format("{} filtered={} limit={} below={}", describe(q), filtered, limit, below));
    Typed typed(q, reference);
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto clear = scope_guard([] { numbered.clear(); });
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0,"threshold":{},"max_missing":1}}}},
      {}"limit":{},"count_limit":-1,"get_scores":true,"fields":["id"]}})", below, filtered ? R"("filter":["cat_s:y"],)" : "", limit),
      req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    ASSERT_OK(req);
    const auto& list = *req->docList();
    EXPECT_EQ((int64_t)hits.size(), list.found);
    if (list.found_complete) {
      EXPECT_EQ(std::ranges::count(hits, 0, &Oracle::Match::lacks), *list.found_complete);
    }
    hits.resize(std::min(hits.size(), (size_t)limit));
    ASSERT_EQ((int32_t)hits.size(), list.row_count);
    if (hits.empty()) continue;
    auto ids = std::get<api::ColStr>(list.columns.at("id").kind).v;
    auto prices = std::get<api::ColFloat>(list.columns.at("_score_").kind).v;
    for (size_t n = 0; n < hits.size(); n++) {
      EXPECT_EQ(std::to_string(hits[n].doc), ids[n]);
      EXPECT_EQ(std::bit_cast<uint32_t>(hits[n].score), std::bit_cast<uint32_t>(prices[n]));
    }
    ASSERT_FALSE(HasFailure());
  }
}

// Lists of a query that relaxes, whatever is around the query and the list does with its
// hits. The reference has the documents of each step, of which the first one with enough
// results counts.
// That a scorer is asked for documents before the last ones it passed over hardly ever
// comes up here, where the floor follows from the hits: scorers draws its floors for that.
TEST_F(TypoToleranceTest, listsWithSteps) {
  FanoutGrainGuard grain(1);  // of the adaptive ones, which else are serial here
  size_t moved = 0;  // lists that are not just by score
  size_t tied = 0;  // those that end between equal scores of two segments
  size_t cutShort = 0;  // counts
  size_t entered = 0;  // lists that get documents which ranking has not kept
  size_t spared = 0;   // lists whose page is full, so that no word may be missing
  std::array<size_t, 3> settled = {};  // lists by their last step
  std::array<size_t, 3> apart = {};  // those with another list in the request that ended elsewhere
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests, disableTopDocsFilterFold, TopDocsReq::forgetFirstDocsForTests);
  enum Groups { NONE, COLLAPSE, DIVERSIFY };
  // A list and what is expected of it.
  struct Listed {
    std::string body;
    int32_t step;
    std::vector<Hit> hits;
    size_t found, complete, limit, offset;
    int64_t countLimit;
    std::optional<int64_t> completeCounted;
    std::map<std::string, int64_t> categories;
    bool omits, asksRows, enters, facet, scored;
  };
  // The lists that are not by score.
  auto factor = [](const Hit& hit) { return -(double)factorOf(hit.doc); };
  const std::pair<const char*, SortKeys> sorts[] = {
    {R"("factor_i desc")", [&](const Hit& hit) { return std::array{(double)hit.lacks, (double)hit.count.typos, factor(hit)}; }},
    {R"(["score desc","factor_i desc"])", [&](const Hit& hit) { return std::array{(double)hit.lacks, -(double)hit.score, factor(hit)}; }},
    {R"(["factor_i desc","_missing_"])", [&](const Hit& hit) { return std::array{factor(hit), (double)hit.lacks, -(double)hit.score}; }},
    {R"(["_typos_","factor_i desc"])", [&](const Hit& hit) { return std::array{(double)hit.lacks, (double)hit.count.typos, factor(hit)}; }},
    {R"(["_missing_","_spacing_ desc"])", [](const Hit& hit) { return std::array{(double)hit.lacks, -(double)hit.count.spacing, -(double)hit.score}; }},
    {R"(["_typos_ + 2 * _spacing_","factor_i desc"])",
     [&](const Hit& hit) { return std::array{(double)hit.lacks, (double)hit.count.typos + 2 * hit.count.spacing, factor(hit)}; }},
  };
  auto inX = [](size_t doc) { return doc % 3 == 0; };  // see indexDocs
  for (int round = 0; round < 7; round++) {
    bool large = round >= 5;  // more than a window
    if (round == 6) indexFarApart();
    else indexRandom(large ? 2 : 1 + (size_t)round, large ? 6000 : 150);
    int64_t maxDoc = 0;
    for (auto& segment : reader->segments()) maxDoc += segment.maxDoc();
    for (int i = 0; i < (int)scaleTestWork(large ? 2 : 4); i++) {
      auto q = randomQuery(rng() % 8 == 0 ? 1 : 2 + rng() % 3);
      q.minMatch = 0;
      auto needed = std::ranges::count_if(q.places, &Oracle::Place::needed);
      int32_t missing = rng() % 2 ? 2 : (int32_t)(rng() % 3);
      int32_t mayLack = std::min((int32_t)(q.places.size() - (size_t)std::max<ptrdiff_t>(needed, 1)), missing);
      // Another one that may be beside it, and has all its words.
      auto beside = randomQuery(1 + rng() % 2);
      beside.minMatch = beside.omissions = 0;
      std::vector<Hit> matches[3];
      std::optional<std::vector<Hit>> afterNone[3];  // if the list has nothing in its first step
      std::map<size_t, Hit> others[3];
      auto hitsOf = [&](Oracle::Query ofStep, int32_t step) {
        if (step == 0) ofStep.loosest = std::min(ofStep.loosest, Oracle::Reading::SPACING);
        Oracle oracle(docs, ofStep, rules());
        std::vector<Hit> hits;
        for (const auto& m : oracle.matches()) {
          hits.push_back({.doc = (size_t)m.doc, .score = m.score, .lacks = m.lacks, .count = *oracle.counts(m.doc)});
        }
        return hits;
      };
      auto listHits = [&](int32_t step, bool foundNone) {
        auto ofStep = q;
        ofStep.omissions = std::min(step, mayLack);
        ofStep.foundNone = foundNone;
        return hitsOf(ofStep, step);
      };
      for (int32_t step = 0; step < 3; step++) {
        // Only the first step reads the words more strictly than the others.
        matches[step] = step == 2 && mayLack < 2 ? matches[1] : listHits(step, false);
        if (step == 2) others[2] = others[1];
        else for (const auto& hit : hitsOf(beside, step)) others[step][hit.doc] = hit;
      }
      Typed typed(q, rules()), typedBeside(beside, rules());
      TypoQuery query(typed.words, q.tie, q.minMatch), besideQuery(typedBeside.words, beside.tie, 0);
      numbered = {&query, &besideQuery};
      const std::string typo = std::format(R"({{"numbered_typo":{{"n":0,"threshold":BELOW,"max_missing":{}}}}})", missing);
      // The other one in the step, if it matches.
      auto other = [&](const Hit& hit, int32_t step) {
        auto found = others[step].find(hit.doc);
        return found == others[step].end() ? std::nullopt : std::optional(found->second);
      };
      auto add = [](Hit& hit, const Hit& more) {
        hit.score += more.score;
        hit.count.typos += more.count.typos;
        hit.count.spacing += more.count.spacing;
      };
      auto hasPhrase = [&](const Hit& hit) {
        auto field = docs[hit.doc].fields.find("body_w");
        return field != docs[hit.doc].fields.end() && std::ranges::any_of(field->second[0] | std::views::pairwise, [&](const auto& two) {
          return std::get<0>(two).text == words->all[0] && std::get<1>(two).text == words->all[1];
        });
      };
      auto box = [&](std::string_view clauses) {
        return std::format(R"({{"numbered_box":{{"threshold":BELOW,"max_missing":{},"box":{{"boolean":{{{}}}}}}}}})", missing, clauses);
      };
      const std::string phrase = std::format(R"({{"constant_score":{{"score":1.5,"query":{{"phrase":{{"field":"body_w","text":"{} {}"}}}}}}}})",
                                             words->all[0], words->all[1]);
      const std::string first = R"({"numbered_part":{"n":0}})", second = R"({"numbered_part":{"n":1}})";
      using Change = std::function<bool(Hit&, int32_t)>;
      struct Form { std::string json; Change change; bool isBox = false; };
      Form forms[] = {
        {typo, [](Hit&, int32_t) { return true; }},
        {std::format(R"({{"boost":{{"query":{},"boost":2}}}})", typo), [](Hit& hit, int32_t) { hit.score *= 2; return true; }},
        {std::format(R"({{"rescore":{{"query":{},"expr":"score * factor_i"}}}})", typo),
         [](Hit& hit, int32_t) { hit.score *= (float)factorOf(hit.doc); return true; }},
        {std::format(R"({{"constant_score":{{"query":{},"score":3}}}})", typo), [](Hit& hit, int32_t) { hit.score = 3; return true; }},
        {std::format(R"({{"boolean":{{"required":[{}],"filter":["cat_s:x"]}}}})", typo), [&](Hit& hit, int32_t) { return inX(hit.doc); }},
        {std::format(R"({{"boolean":{{"required":[{}],"prohibited":["cat_s:x"]}}}})", typo), [&](Hit& hit, int32_t) { return !inX(hit.doc); }},
        {std::format(R"({{"boolean":{{"required":[{}],"optional":[{{"constant_score":{{"query":"cat_s:x","score":1.5}}}}]}}}})", typo),
         [&](Hit& hit, int32_t) { if (inX(hit.doc)) hit.score += 1.5f; return true; }},
        {box(std::format(R"("required":[{},{}],"prohibited":["cat_s:x"])", second, first)), [&](Hit& hit, int32_t step) {
          auto more = other(hit, step);
          if (more) add(hit, *more);
          return more && !inX(hit.doc);
        }, true},
        {box(std::format(R"("required":[{},{{"boolean":{{"optional":[{},{}]}}}}])", first, second, phrase)), [&](Hit& hit, int32_t step) {
          auto more = other(hit, step);
          bool has = hasPhrase(hit);
          if (more && has) {
            more->count = {};  // the phrase is enough
            more->score += 1.5f;
          }
          if (more) add(hit, *more);
          else if (has) hit.score += 1.5f;
          return more || has;
        }, true},
        // Here a step can lose documents.
        {box(std::format(R"("required":[{},{}],"prohibited":[{}])", first, phrase, second)), [&](Hit& hit, int32_t step) {
          hit.score += 1.5f;
          return hasPhrase(hit) && !other(hit, step);
        }, true},
      };
      auto draw = [&](const Form& form, bool prepared) {
        const auto& [json, change, isBox] = form;
        const bool corrects = q.loosest == Oracle::Reading::CORRECTED || (isBox && beside.loosest == Oracle::Reading::CORRECTED);
        const bool goesOn[] = {corrects || mayLack > 0, mayLack > 1, false};
        Listed list;
        const auto* sort = rng() % 3 == 0 ? &sorts[rng() % std::size(sorts)] : nullptr;
        bool filtered = rng() % 4 == 0;
        list.scored = !sort || rng() % 2;
        list.facet = rng() % 3 == 0;
        bool facetOfAll = filtered && list.facet && rng() % 2;
        list.countLimit = std::array<int64_t, 5>{0, -1, -1, -2, 1 + (int64_t)(rng() % 40)}[rng() % 5];
        Groups groups = std::array{NONE, NONE, COLLAPSE, DIVERSIFY}[rng() % 4];
        enum { EXPAND, GROUP, DROP } missing = std::array{EXPAND, GROUP, DROP}[rng() % 3];
        size_t cap = groups == DIVERSIFY ? 1 + rng() % 2 : 1;
        list.limit = std::array<size_t, 8>{0, 1, 1, 2, 5, 10, 60, 900}[rng() % 8];
        list.offset = rng() % 4 ? 0 : rng() % 8;
        list.facet &= groups == NONE;
        facetOfAll &= groups == NONE;
        std::optional<float> minScore;
        if (!matches[2].empty() && rng() % 4 == 0) {
          Hit hit = matches[2][rng() % matches[2].size()];
          if (change(hit, 2)) minScore = hit.score;
        }

        // The hits of a step that the list has, and those that ranking sees.
        std::set<size_t> guarded;
        auto of = [&](int32_t step, std::vector<Hit>& ranked, bool foundNone) {
          std::vector<Hit> hits;
          list.categories.clear();
          if (foundNone && !afterNone[step]) afterNone[step] = listHits(step, true);
          for (Hit hit : foundNone ? *afterNone[step] : matches[step]) {
            if (docs[hit.doc].deleted || !change(hit, step)) continue;
            if (minScore && hit.score < *minScore) continue;
            bool left = !filtered || !inX(hit.doc);
            if (left || facetOfAll) list.categories[inX(hit.doc) ? "x" : "y"]++;
            if (!left) continue;
            if (groups != NONE && missing == DROP && !groupOf(hit.doc)) continue;
            if (step == 0) guarded.insert(hit.doc);
            hit.guarded = guarded.contains(hit.doc);
            hits.push_back(hit);
          }
          ranked = hits;
          rank(hits, sort ? sort->second : nullptr);
          list.complete = (size_t)std::ranges::count(hits, 0, &Hit::lacks);
          if (groups != NONE) {
            std::map<std::pair<int64_t, size_t>, size_t> perKey, completePerKey;
            list.complete = 0;
            std::erase_if(hits, [&](const Hit& hit) {
              auto group = groupOf(hit.doc);
              auto key = group ? std::pair(*group, (size_t)0) : std::pair((int64_t)-1, missing == EXPAND ? 1 + hit.doc : 0);
              if (hit.lacks == 0) list.complete += ++completePerKey[key] <= cap;
              return ++perKey[key] > cap;
            });
          }
          return hits;
        };
        std::vector<Hit> ranked;
        size_t first = of(0, ranked, false).size();
        // If the page is full, and nothing but the page is asked for, it is the same without the
        // steps in which more words may be missing.
        const bool full = !isBox && list.limit > 0 && first >= list.offset + list.limit && !sort && groups == NONE
            && list.countLimit == 0 && !list.facet;
        // Around the edge too.
        int64_t below = std::array<int64_t, 6>{1, 3, 20, 100, (int64_t)first + 1, std::max<int64_t>((int64_t)first, 1)}[rng() % 6];
        for (list.step = 0;; list.step++) {
          list.hits = of(list.step, ranked, list.step > 0 && first == 0 && !isBox);
          list.found = list.hits.size();
          size_t unselected = facetOfAll && list.categories.contains("x") ? list.categories.at("x") : 0;
          if (!goesOn[list.step] || (list.found > 0 && (int64_t)(list.found + unselected) >= below)) break;
        }
        if (full) list.step = std::min(list.step, corrects ? 1 : 0);
        list.omits = list.step > 0 && mayLack > 0 && !full;
        spared += full && mayLack > 0 && (int64_t)first < below;
        settled[(size_t)list.step]++;
        moved += !sort && !std::ranges::is_sorted(list.hits, std::greater<>(), &Hit::score);
        if (size_t end = list.offset + list.limit; !sort && list.limit > 0 && end < list.hits.size()) {
          const Hit &last = list.hits[end - 1], &next = list.hits[end];
          tied += last.score == next.score && last.lacks == next.lacks && last.doc / perSegment != next.doc / perSegment;
        }

        auto byScore = ranked;
        std::ranges::sort(byScore, [](const Hit& a, const Hit& b) { return a.score == b.score ? a.doc < b.doc : a.score > b.score; });
        size_t rows = list.limit == 0 ? 0 : list.offset + list.limit;
        if (rows > 0 && goesOn[list.step]) rows = std::max(rows, (size_t)std::min(below, maxDoc));
        auto kept = std::span(byScore).first(std::min(byScore.size(), rows));
        auto behind = std::span(byScore).subspan(kept.size());
        list.enters = std::ranges::contains(behind, true, &Hit::guarded)
            && std::ranges::any_of(kept, [](const Hit& hit) { return hit.lacks > 0; });
        list.asksRows = list.omits && groups == NONE && !sort && !TopDocsReq::forgetFirstDocsForTests && list.limit > 0;
        // Of a large page it may not be asked whether the rows have all words.
        if (!list.enters && rows > 100) list.asksRows = false;

        if (&form != &forms[2]) {
          list.completeCounted = (int64_t)list.complete;
          if (&form <= &forms[1] && (!filtered || facetOfAll || disableTopDocsFilterFold)
              && !minScore && !prepared && list.countLimit > 0) {
            // Of the first matches in each segment.
            std::ranges::sort(ranked, {}, &Hit::doc);
            std::map<size_t, int64_t> seen;
            list.completeCounted = std::ranges::count_if(ranked, [&](const Hit& hit) {
              return seen[hit.doc / perSegment]++ < list.countLimit && hit.lacks == 0;
            });
          }
        }

        std::string settings;
        settings += std::format(R"("count_limit":{},)", list.countLimit);
        if (sort) settings += std::format(R"("sort":{},)", sort->first);
        if (facetOfAll) settings += R"("filter":[{"query":"cat_s:y","except_ops":["cats"],"selection":true}],)";
        else if (filtered) settings += R"("filter":["cat_s:y"],)";
        if (minScore) settings += std::format(R"("min_score":{},)", *minScore);
        static constexpr const char* MISSING[] = {"expand", "group", "drop"};
        if (groups == COLLAPSE) {
          settings += std::format(R"("collapse":{{"field":"group_i","missing":"{}"}},)", MISSING[missing]);
        } else if (groups == DIVERSIFY) {
          settings += std::format(R"("diversify":{{"field":"group_i","missing":"{}","max_per_key":{}}},)", MISSING[missing], cap);
        }
        if (list.facet) settings += R"("ops":{"cats":{"field_facet":{"field":"cat_s"}}},)";
        std::string withSteps = json;
        withSteps.replace(withSteps.find("BELOW"), 5, std::to_string(below));
        list.body = std::format(R"({{"query":{},{}"limit":{},"offset":{},"get_scores":{},"fields":["id","_missing_","_typos_","_spacing_"]}})",
                                withSteps, settings, list.limit, list.offset, list.scored);
        return list;
      };
      auto check = [&](const Listed& expected, const LocalReq& req, std::string_view name) {
        std::vector<const api::DocList*> batches;
        for (auto* response : req.responses) {
          if (auto* op = response->proto.ops.find(name)) batches.push_back((**op).docList());
        }
        ASSERT_FALSE(batches.empty());
        const auto& list = *batches.front();
        int64_t countLimit = expected.countLimit, found = (int64_t)expected.found, complete = (int64_t)expected.complete;
        ASSERT_EQ(expected.step, stepOf(req, name).step);
        ASSERT_EQ(countLimit != 0, list.found.has_value());
        bool expectsComplete = countLimit != 0 && expected.omits;
        // A lower-bound response can omit zero if the tally ran out of budget.
        if (!expectsComplete || !list.found_gte || expected.completeCounted.value_or(0) > 0) {
          ASSERT_EQ(expectsComplete, list.found_complete.has_value());
        }
        if (list.found_estimated) {
          EXPECT_EQ(-2, countLimit);
          EXPECT_LE(list.found_complete.value_or(0), *list.found);
          EXPECT_EQ(complete, list.found_complete.value_or(complete));
        } else if (list.found_gte) {
          EXPECT_GE(found, *list.found);
          EXPECT_LE(list.found_complete.value_or(0), complete);
          if (expectsComplete && expected.completeCounted) {
            EXPECT_EQ(*expected.completeCounted, list.found_complete.value_or(0));
          }
          EXPECT_LE(list.found_complete.value_or(0), *list.found);
          if (countLimit > 0) {
            EXPECT_EQ(std::max(countLimit, list.found_complete.value_or(0)), *list.found);
            cutShort++;
          }
        } else if (countLimit != 0) {
          EXPECT_EQ(found, *list.found);
          EXPECT_EQ(complete, list.found_complete.value_or(complete));
        }
        const auto& hits = expected.hits;
        if (expected.facet && !hits.empty()) {
          EXPECT_EQ(expected.categories, counts(*batches.back()->ops.at("cats")->facetResult()));
        }
        size_t rows = hits.size() > expected.offset ? std::min(expected.limit, hits.size() - expected.offset) : 0;
        size_t h = 0;
        for (const auto* batch : batches) {
          ASSERT_LE(h + (size_t)batch->row_count, rows);
          if (batch->row_count == 0) continue;
          auto ids = std::get<api::ColStr>(batch->columns.at("id").kind).v;
          std::span<const float> scores;
          if (expected.scored) scores = std::get<api::ColFloat>(batch->columns.at("_score_").kind).v;
          for (size_t i = 0; i < ids.size(); i++, h++) {
            const Hit& hit = hits[expected.offset + h];
            ASSERT_EQ(std::to_string(hit.doc), ids[i]) << h << " lacks " << hit.lacks;
            if (expected.scored) {
              EXPECT_EQ(hit.score, scores[i]) << h;
            }
            EXPECT_EQ(hit.count, countOf(*batch, i)) << h;
          }
        }
        ASSERT_EQ(rows, h);
      };
      for (const auto& form : forms) {
        // Only alone or with a boost is it counted while it is ranked.
        for (int n = 0; n < (round == 6 && form.json == typo ? 30 : 6); n++) {
          disableTopDocsFilterFold = rng() % 2;
          TopDocsReq::forgetFirstDocsForTests = rng() % 4 == 0;
          TypoQuery::lookAheadForTests = rng() % 2;
          bool prepared = rng() % 8 == 0;
          // Lists of a request, which run again or not as each of them needs it.
          std::vector<Listed> lists;
          std::string ops;
          for (size_t l = 1 + (size_t)(rng() % 4 == 0); l > 0; l--) {
            lists.push_back(draw(form, prepared));
            ops += std::format(R"({}"q{}":{{"top_docs":{}}})", ops.empty() ? "" : ",", lists.size() - 1, lists.back().body);
          }
          SCOPED_TRACE(std::format("round {} query {} ({}): {}", round, i, describe(q), ops));
          // One after the other, side by side, or as there are cores, which changes the order.
          int32_t maxParallel = std::array{1, -1, 0}[(size_t)n % 3];
          std::optional<SkipStatsScope> stats;
          if (maxParallel != 0) stats.emplace();  // they would keep it from that
          auto req = localReq(helper.getSearchEngine());
          req->testForcePrepare = prepared;
          ASSERT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, std::format(R"({{"ops":{{{}}}}})", ops)), req->mr));
          req->collection("main").execute(maxParallel);
          ASSERT_OK(req);
          for (size_t l = 0; l < lists.size(); l++) {
            SCOPED_TRACE(l);
            check(lists[l], *req, std::format("q{}", l));
            if (HasFailure()) return;
          }
          if (lists.size() == 2) {
            for (const auto& list : lists) apart[(size_t)list.step] += lists[0].step != lists[1].step;
          } else if (lists[0].asksRows && stats) {
            EXPECT_EQ(lists[0].enters, SkipStats::typoFrontDocsScored > 0);
            entered += lists[0].enters;
          }
        }
      }
    }
    numbered.clear();
  }
  for (size_t of : settled) EXPECT_GT(of, 0u);
  if (effort < 3) return;  // too few lists to be sure of the rare ones
  EXPECT_GT(moved, 5u);
  EXPECT_GT(tied, 5u);
  EXPECT_GT(entered, 0u);
  EXPECT_GT(spared, 5u);
  EXPECT_GT(cutShort, 5u);
  for (size_t of : settled) EXPECT_GT(of, 50u);
  for (size_t of : apart) EXPECT_GT(of, 10u);
}

// The line is where the last guarded document is by its final score, on the page or not.
TEST_F(TypoToleranceTest, lineByFinalScores) {
  struct Row { const char* body; int points; int brand = 0; };
  const Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  SearchOverridesGuard guard(TopDocsReq::forgetFirstDocsForTests);
  const char *guarded = "summer garden", *corrected = "sumer garden", *lacking = "summer other";
  // The ids in their order, and the counts.
  auto listed = [&](std::vector<Row> rows, size_t segments, std::string settings, std::string rescore = "") {
    std::vector<Doc> indexed;
    for (size_t i = 0; i < rows.size(); i++) {
      auto [body, points, brand] = rows[i];
      indexed.push_back(flatdoc("id", std::to_string(i), "body_w", body, "points_i", points, "brand_i", brand));
    }
    for (size_t n = 0, each = rows.size() / segments; n < segments; n++) {
      EXPECT_TRUE(helper.indexAll(std::span(indexed).subspan(n * each, each), UpdateMessage::COMMIT).success);
    }
    std::string lists[2];
    for (bool known : {false, true}) {
      TopDocsReq::forgetFirstDocsForTests = !known;
      numbered = {&query};
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(R"({{"query":{{"rescore":{{"query":{{"numbered_typo":{{"n":0,"threshold":2}}}},"expr":"points_i"{}}}}},)"
                                    R"("count_limit":-1,"fields":["id"],{}}})", rescore, settings), req->rawRequest(), req->mr);
      req->collection("main").execute();
      EXPECT_TRUE(req->ok()) << req->toString();
      EXPECT_EQ(1, stepOf(*req).step);
      for (auto id : std::get<api::ColStr>(req->docList()->columns.at("id").kind).v) lists[known] += std::string(id) + " ";
      lists[known] += std::format("of {}, {} complete", req->docList()->found.value_or(-1), req->docList()->found_complete.value_or(-1));
      numbered.clear();
    }
    helper.clear();
    EXPECT_EQ(lists[0], lists[1]);
    return lists[1];
  };
  const std::string ten = R"("limit":10)";
  EXPECT_EQ("0 2 1 of 3, 2 complete", listed({{guarded, 10}, {corrected, 8}, {lacking, 12}}, 1, ten));
  EXPECT_EQ("1 0 2 of 3, 2 complete", listed({{guarded, 1}, {corrected, 8}, {lacking, 12}}, 1, ten));
  EXPECT_EQ("2 1 0 of 3, 2 complete", listed({{corrected, 7}, {corrected, 8}, {lacking, 12}}, 1, ten));
  EXPECT_EQ("2 1 of 4, 3 complete", listed({{guarded, 1}, {corrected, 7}, {corrected, 8}, {lacking, 12}}, 1, R"("limit":2)"));
  // What has less than the least score is not in the list, even if it is known from before.
  EXPECT_EQ("2 1 of 2, 1 complete", listed({{guarded, 1}, {corrected, 8}, {lacking, 12}}, 1, ten, R"(,"min_score":5)"));
  EXPECT_EQ("2 1 of 2, 1 complete", listed({{guarded, 1}, {corrected, 8}, {lacking, 12}}, 1, ten + R"(,"min_score":5)"));

  // One brand has the first row and the last guarded document, which is in the other segment.
  std::vector<Row> brands(102, {guarded, 5, 1});
  brands[0].points = 10;
  brands[99].points = 1;
  brands[50] = {lacking, 12, 2};
  brands[51] = {corrected, 7, 3};
  const std::string byBrand = R"("limit":2,"collapse":"brand_i")";
  EXPECT_EQ("0 51 of 3, 2 complete", listed(brands, 2, byBrand));
  std::ranges::reverse(brands);
  EXPECT_EQ("101 50 of 3, 2 complete", listed(brands, 2, byBrand));
}

// The line is where the last document is that the list had in its first step, whether the
// words are in one query or in several, and whatever the list does with its documents.
TEST_F(TypoToleranceTest, lineOfTheFirstStep) {
  struct Row { const char* body; int points, brand; };
  SchemaBuilder schema;
  auto& near = schema.templ("_v");
  near.type = api::FieldDef::FieldClass::VECTOR;
  near.column = true;
  near.metric = api::VectorMetric::L2;
  auto index = [&](const std::vector<Row>& rows, size_t segments) {
    helper.clear();
    schema.set(helper.collection());
    std::vector<Doc> indexed;
    for (auto [body, points, brand] : rows) {
      indexed.push_back(flatdoc("id", std::to_string(indexed.size()), "body_w", body, "points_i", points, "brand_i", brand,
                                "near_v", std::vector<float>{(float)points}));
    }
    for (size_t n = 0, each = rows.size() / segments; n < segments; n++) {
      ASSERT_TRUE(helper.indexAll(std::span(indexed).subspan(n * each, each), UpdateMessage::COMMIT).success);
    }
  };
  const std::vector<Oracle::Field> fields{{.name = "body_w"}};
  const Oracle::Query all{.places = {{"camera", 0}, {"red", 1}, {"bag", 2}}, .fields = fields}, some{.places = {{"red", 0}, {"bag", 1}}, .fields = fields},
      camera{.places = {{"camera", 0}}, .fields = fields}, winter{.places = {{"winter", 0}}, .fields = fields};
  Typed typed[] = {{all, rules()}, {some, rules()}, {camera, rules()}, {winter, rules()}};
  std::deque<TypoQuery> queries;
  for (const auto& words : typed) queries.emplace_back(words.words, 0, 0);
  struct Input { std::vector<const TypoQuery*> queries; std::string box; };
  std::vector<Input> inputs{
    {{&queries[0]}, R"({"numbered_part":{"n":0}})"},
    // All of them are near, which has to be found out before their scorers can tell.
    {{&queries[0]}, R"({"boolean":{"required":[{"numbered_part":{"n":0}},{"knn":{"field":"near_v","query":[0],"k":10,"exact":true}}]}})"},
    {{&queries[1], &queries[2]}, R"({"boolean":{"required":[{"numbered_part":{"n":1}},{"numbered_part":{"n":0}}]}})"},
    {{&queries[1], &queries[2], &queries[3]},
     R"({"boolean":{"required":[{"boolean":{"optional":[{"numbered_part":{"n":1}},{"numbered_part":{"n":2}}]}},{"numbered_part":{"n":0}}]}})"},
  };
  SearchOverridesGuard guard(TopDocsReq::forgetFirstDocsForTests);
  auto cleaner = scope_guard([] { numbered.clear(); });
  // The points are the scores. In every length of the page.
  auto expect = [&](const std::string& ids, const std::string& settings) {
    for (const auto& input : inputs) {
      numbered = input.queries;
      for (size_t limit = 1; limit <= ids.size() + 1; limit++) {
        for (bool known : {false, true}) {
          SCOPED_TRACE(std::format("{} {} limit {} known {}", input.box, settings, limit, known));
          TopDocsReq::forgetFirstDocsForTests = !known;
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{{"rescore":{{"query":{{"numbered_box":{{"threshold":20,"box":{}}}}},"expr":"points_i"}}}},)"
                                        R"("fields":["id"],{}"limit":{}}})", input.box, settings, limit), req->rawRequest(), req->mr);
          req->collection("main").execute(false);
          ASSERT_OK(req);
          std::string found;
          for (auto id : std::get<api::ColStr>(req->docList()->columns.at("id").kind).v) found += id;
          EXPECT_EQ(ids.substr(0, limit), found);
        }
      }
    }
  };
  for (size_t segments : {1, 2}) {
    // Only 0 is in the first step, and not the first of its brand; 1 and 4 have all words too.
    index({{"camera red bag", 5, 1}, {"camra red bag", 3, 3}, {"camera red", 12, 2},
           {"camera bag", 7, 3}, {"camra red bag", 10, 1}, {"camera bag", 2, 2}}, segments);
    expect("402315", "");
    expect("40231", R"("min_score":3,)");
    expect("243", R"("min_score":6,)");  // the first step has none
    expect("014532", R"("sort":"points_i asc",)");
    expect("0432", R"("sort":"points_i asc","min_score":5,)");
    expect("423", R"("collapse":"brand_i",)");
    expect("423", R"("diversify":{"field":"brand_i","max_per_key":1},)");
    expect("015", R"("sort":"points_i asc","collapse":"brand_i",)");
    expect("243", R"("collapse":"brand_i","min_score":6,)");
  }
  index({{"camera red bag", 10, 1}, {"camra red bag", 1, 2}, {"camera red", 5, 3}}, 1);
  for (const char* settings : {"", R"("collapse":"brand_i",)", R"("min_score":1,)"}) expect("021", settings);

  // The only one of the first step is excluded by a correction. Then nothing holds the line.
  inputs = {{{&queries[0], &queries[3]}, R"({"boolean":{"required":[{"numbered_part":{"n":0}}],"prohibited":[{"numbered_part":{"n":1}}]}})"}};
  index({{"camera red bag wintr", 5, 1}, {"camra red bag", 3, 2}, {"camera red", 8, 3}, {"winter", 1, 4}}, 1);
  for (const char* settings : {"", R"("collapse":"brand_i",)"}) expect("21", settings);
}

// A least score can keep a document out of the first step that has a better score later.
TEST_F(TypoToleranceTest, lineWithoutWhatWasNotListed) {
  std::string text = "summer garden";
  for (int i = 0; i < 60; i++) text += " other";
  std::vector<Doc> indexed{flatdoc("id", "typed", "points_i", 1, "brand_i", 1, "title_w", "sumer gardan", "body_w", text),
                           flatdoc("id", "lacking", "points_i", 1000, "brand_i", 2, "title_w", "summer")};
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT).success);
  const Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "title_w", .weight = 40}, {.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto cleaner = scope_guard([] { numbered.clear(); });
  SearchOverridesGuard guard(TopDocsReq::forgetFirstDocsForTests);
  auto search = [&](int below, std::string settings) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"rescore":{{"query":{{"numbered_typo":{{"n":0,"threshold":{}}}}},"expr":"score * points_i"}}}},)"
                                  R"("get_scores":true,"fields":["id"]{}}})", below, settings), req->rawRequest(), req->mr);
    req->collection("main").execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    std::vector<std::pair<std::string, float>> rows;
    auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); i++) rows.push_back({std::string(ids[i]), scores[i]});
    return rows;
  };
  float first = search(1, "").at(0).second, later = search(10, "").at(0).second;
  ASSERT_LT(first, later);
  for (bool known : {false, true}) {
    TopDocsReq::forgetFirstDocsForTests = !known;
    for (std::string settings : {"", R"(,"collapse":"brand_i")"}) {
      EXPECT_EQ("typed", search(10, settings).at(0).first);
      settings += std::format(R"(,"min_score":{})", (first + later) / 2);
      auto rows = search(10, settings);
      ASSERT_EQ(2u, rows.size());
      EXPECT_EQ("lacking", rows[0].first);
    }
  }
}

std::pair<std::vector<int32_t>, std::vector<float>> matchesOf(Query::Weight& weight, IndexReader::Segment& segment) {
  MemPool pool;
  std::vector<int32_t> docs((size_t)segment.maxDoc());
  std::vector<float> scores(docs.size());
  auto* scorer = weight.createScorer(pool, segment);
  int32_t n = scorer == nullptr ? 0 : scorer->fillScoreBlock(docs.data(), scores.data(), segment.maxDoc(), segment.maxDoc());
  docs.resize((size_t)n);
  scores.resize((size_t)n);
  return {docs, scores};
}

// Documents that have every word at its highest score have what the limits say, to
// the last bit: the limits are added up in the order of the scores.
TEST_F(TypoToleranceTest, scoresAtTheLimit) {
  static constexpr std::string_view WORDS[] = {"alpha", "bravo", "charlie", "delta", "foxtrot"};
  static constexpr size_t PERIODS[] = {1, 2, 3, 5, 7};
  std::vector<Doc> indexed;
  for (size_t i = 0; i < 3 * 4096; i++) {
    Doc& doc = indexed.emplace_back(flatdoc("id", std::to_string(i)));
    for (size_t f = 0; f < std::size(FIELDS); f++) {
      std::string text;
      for (size_t w = 0; w < std::size(WORDS); w++) text += i % (PERIODS[w] * (f + 1)) == 0 ? std::string(WORDS[w]) + " " : "other ";
      doc.push_back({std::string(FIELDS[f]), text});
    }
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];
  for (int i = 0; i < 60; i++) {
    Oracle::Query q{.tie = i % 2 ? 0.3f : 1.0f};
    for (auto field : FIELDS) q.fields.push_back({.name = std::string(field), .weight = 0.5f + (float)(rng() % 1000) / 400.0f});
    std::vector<std::string_view> chosen(std::begin(WORDS), std::end(WORDS));
    if (i % 3 == 2) chosen = {"alphabravo", "charlie", "delta", "foxtrot"};  // one of them a split
    std::ranges::shuffle(chosen, rng);
    for (size_t p = 0; p < 4; p++) q.places.push_back({std::string(chosen[p]), (int32_t)p});
    if (i % 4 == 3) q.minMatch = 2;
    Typed typed(q, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch);
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    auto [found, scores] = matchesOf(*weight, segment);
    ASSERT_EQ(*std::ranges::max_element(scores), scores[0]);  // document 0 has every word
    checkLimits(*weight, segment, found, scores);
    if (HasFailure()) return;
  }
}

// Words that stand in few places of the index, so that for a few hits most of it
// can be passed over. Some documents are deleted.
void TypoToleranceTest::indexFormsInPlaces(bool withHoles) {
  static constexpr std::string_view FORMS[] = {"summer", "sumer", "sum mer", "winter", "wintr", "summerwinter", "garden"};
  for (size_t i = 0; i < 3 * 9000; i++) {
    auto& doc = docs.emplace_back();
    doc.deleted = rng() % 10 == 0;
    for (size_t f = 0; f < 2; f++) {
      auto& value = doc.fields[std::string(FIELDS[f])].emplace_back();
      for (size_t n = 1 + rng() % 8; n > 0; n--) {
        size_t form = rng() % std::size(FORMS);
        bool here = (i / 2500 * 7 + form * 5) % 11 < 4 && (i / 250 + form) % 3 != 0;
        for (auto word : std::views::split(here ? FORMS[form] : "other", ' ')) {
          value.push_back({std::string(std::string_view(word)), (int32_t)value.size()});
        }
      }
    }
  }
  indexDocs(9000, withHoles);
}

// Where only the word as typed can have the floor, the next of its documents may be
// far away, and those with another spelling before it.
TEST_F(TypoToleranceTest, otherReadingsBehindAWindow) {
  docs.resize(4000);
  for (size_t i = 0; i < docs.size(); i++) {
    // Looking for the last ones means reading text, which is worth a closer look.
    std::vector<std::string> text(8, "other");
    if (i % 16 == 5) {
      if (i >= 256 && i < 1280) text[0] = "summer";
      else if (i < 2900) text = {"sumer", "sumer", "sumer"};
      else text = {"sum", "mer"};
    }
    auto& value = docs[i].fields["body_w"].emplace_back();
    for (auto& word : text) value.push_back({word, (int32_t)value.size()});
  }
  indexDocs(docs.size());
  for (int i = 0; i < 4; i++) checkScorers({.places = {{"summer", 0}}, .fields = {{.name = "body_w"}}});
}

// A document that a mask finds may have more than any of the last window that was read.
TEST_F(TypoToleranceTest, scoresBehindAMask) {
  docs.resize(9000);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["body_w"].emplace_back();
    value.push_back({i < 200 ? "summer" : i == 6000 ? "sumer" : "other", 0});
    for (int32_t n = 1; n < 4 && i != 6000; n++) value.push_back({"other", n});
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"summer", 0}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  MemPool pool;
  Query::Context context(pool, *reader);
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto& segment = reader->segments()[0];
  auto* any = weight->createScorer(pool, segment);
  ASSERT_EQ(6000, any->advance(6000));
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  auto* scorer = weight->createScorer(pool, segment);
  scorer->setMinCompetitiveScore(any->score());
  EXPECT_EQ(0, scorer->next());
  uint64_t mask = 1ULL << (6000 % 64);
  scorer->intersectCandidateBits({&mask, 1}, 6000 / 64 * 64);
  EXPECT_EQ(1ULL << (6000 % 64), mask);
  EXPECT_EQ(6000, scorer->advanceWindow(6000, 6001));
  EXPECT_EQ(any->score(), scorer->score());
}

// The current document may be asked about again when windows behind it are decided. The
// window that it was in is not there any more.
TEST_F(TypoToleranceTest, askedAgainBehindAWindow) {
  docs.resize(2000);
  for (size_t i = 0; i < docs.size(); i++) docs[i].fields["body_w"] = {{{i < 200 || i == 500 ? "summer" : "other", 0}}};
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"summer", 0}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  MemPool pool;
  Query::Context context(pool, *reader);
  auto* scorer = query.createWeight(context, 0)->createScorer(pool, reader->segments()[0]);
  EXPECT_EQ(10, scorer->advanceWindow(10, 2000));
  EXPECT_EQ(50, scorer->advanceWindow(50, 2000));
  std::array<uint64_t, 16> words = {};
  scorer->fillWindowBits(words, 51, 1000);
  uint64_t mask = 1ULL << 50;
  scorer->intersectCandidateBits({&mask, 1}, 0);
  words = {};
  scorer->fillWindowBits(words, 200, 450);
  EXPECT_TRUE(std::ranges::all_of(words, [](uint64_t word) { return word == 0; }));
}

// Documents that are only counted lie between the windows that can have the best ones.
TEST_F(TypoToleranceTest, countsFarBehindTheBest) {
  docs.resize(45000);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["body_w"].emplace_back();
    bool best = i < 20 || i == 40000;
    if (i % 3 == 0 || best) value.push_back({"summer", 0});
    for (int32_t n = 1; n < 6 && !best; n++) value.push_back({"other", n});
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"summer", 0}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  TypoQuery::lookAheadForTests = true;
  SkipStatsScope stats;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"numbered_typo":{"n":0}},"limit":21,"count_limit":-1,"fields":["id"]})", req->rawRequest(), req->mr);
  req->collection("main").execute();
  numbered.clear();
  ASSERT_OK(req);
  EXPECT_EQ(15000 + 14, req->docList()->found);
  EXPECT_LT(SkipStats::typoDocsScored, 1500);
  EXPECT_EQ("40000", std::get<api::ColStr>(req->docList()->columns.at("id").kind).v[20]);
}

// What a list with documents that lack words scores, and how it counts them. Few have all
// words as typed.
TEST_F(TypoToleranceTest, workForOmissions) {
  docs.resize(45000);
  for (size_t i = 0; i < docs.size(); i++) {
    auto& value = docs[i].fields["body_w"].emplace_back();
    value.push_back({"summer", 0});
    if (i % 3 != 1) value.push_back({i < 6 ? "garden" : "gardan", 1});
    for (int32_t n = 2; n < 7 && i >= 20; n++) value.push_back({"other", n});
  }
  indexDocs(docs.size());
  Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  // The filter, which all have, keeps ranking from counting. The second time the counts of
  // segments may be known.
  struct Case { int limit; int64_t found, complete; const char* filter; };
  for (auto [limit, found, complete, filter] : {Case{0, 0, 0, ""}, {-1, 45000, 30000, ""}, {-1, 45000, 30000, ""}, {40, 40, 27, ""},
                                                {40, 30000, 30000, R"("filter":["body_w:summer"],)"}}) {
    SCOPED_TRACE(std::format("{} {}", limit, filter));
    numbered = {&query};
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0,"threshold":10}}}},{}"limit":10,"count_limit":{},"fields":["id"]}})",
                                  filter, limit), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    numbered.clear();
    ASSERT_OK(req);
    EXPECT_EQ(1, stepOf(*req).step);
    const auto& list = *req->docList();
    EXPECT_EQ(found, list.found.value_or(0));
    EXPECT_EQ(complete, list.found_complete.value_or(0));
    EXPECT_EQ(limit > 0, list.found_gte);
    EXPECT_LE(SkipStats::typoFrontDocsScored, 30000);
    EXPECT_LT(SkipStats::typoDocsScored - SkipStats::typoFrontDocsScored, 1500);
  }
}

// Titles that lack a word are ahead of the documents of the first step, which are long
// texts. Some long titles with corrections come in between. Most of the documents have them
// in long texts and are behind all of these, where there are no such titles.
TEST_F(TypoToleranceTest, workAfterTheFirstStep) {
  docs.resize(30000);
  auto inX = [](size_t doc) { return doc % 3 == 0; };  // see indexDocs
  auto write = [&](size_t doc, const char* field, std::vector<const char*> words, size_t others) {
    auto& value = docs[doc].fields[field].emplace_back();
    words.resize(words.size() + others, "other");
    for (const char* word : words) value.push_back({word, (int32_t)value.size()});
  };
  for (size_t i = 0; i < docs.size(); i++) {
    size_t n = i % 10000;
    if (n < 200) {
      write(i, "title_w", {"summer"}, 0);
      continue;
    }
    // The words are rare in titles, or they would be worth little there.
    write(i, "title_w", n < 230 ? std::vector{"sumer", "garden"} : std::vector{"other"}, n >= 210 && n < 230 ? 12 : 0);
    write(i, "body_w", {n == 9999 ? "summer" : "sumer", "garden"}, n == 9999 ? 60 : 30);
  }
  indexDocs(10000);
  Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "title_w", .weight = 40}, {.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  struct Result { std::vector<std::string> ids; int64_t complete, scored; };
  auto run = [&](bool known, bool filtered, std::string_view settings) {
    TopDocsReq::forgetFirstDocsForTests = !known;
    numbered = {&query};
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0,"threshold":10}}}},{}"fields":["id"]}})", settings),
                      req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    numbered.clear();
    EXPECT_TRUE(req->ok()) << req->toString();
    EXPECT_EQ(1, stepOf(*req).step);
    EXPECT_EQ(!known ? 0u : filtered ? 2u : 3u, stepOf(*req).first.value_or(std::span<const segdoc>()).size());
    auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    return Result{{ids.begin(), ids.end()}, req->docList()->found_complete.value_or(0), SkipStats::typoFrontDocsScored};
  };
  SearchOverridesGuard guard(disableTopDocsFilterFold, TopDocsReq::forgetFirstDocsForTests);
  disableTopDocsFilterFold = true;
  // Of the first 211 matches of a segment 11 have all words: together as many as are known
  // from the rows and the first step. Without a filter for the list alone, ranking stops
  // counting there.
  for (int countLimit : {0, -1, 211}) {
    for (const char* filter : {"", R"("filter":["cat_s:y"],)",
                               R"("filter":[{"query":"cat_s:y","except_ops":["cats"],"selection":true}],"ops":{"cats":{"field_facet":{"field":"cat_s"}}},)"}) {
      for (int limit : {10, 100}) {
        auto settings = std::format(R"({}"limit":{},"count_limit":{},)", filter, limit, countLimit);
        SCOPED_TRACE(settings);
        bool filtered = *filter != 0;
        int64_t complete = 0, counted = 0, matches = 0;
        for (size_t i = 0; i < docs.size(); i++) {
          if (i % 10000 == 0) matches = 0;
          if (filtered && inX(i)) continue;
          bool isComplete = i % 10000 >= 200, isCounted = matches++ < countLimit;
          complete += isComplete;
          counted += isComplete && isCounted;
        }
        if (countLimit < 0 || strchr(filter, '{')) counted = complete;
        Result all = run(false, filtered, settings), known = run(true, filtered, settings);
        EXPECT_EQ(all.ids, known.ids);
        EXPECT_EQ(countLimit == 0 ? 0 : counted, all.complete);
        EXPECT_EQ(countLimit == 0 ? 0 : counted, known.complete);
        EXPECT_EQ(complete, all.scored);
        if (limit == 10) {
          EXPECT_EQ(0, known.scored);  // titles with both words fill the page
          continue;
        }
        EXPECT_NE(all.ids.end(), std::ranges::find(all.ids, std::string("19999")));
        EXPECT_NE(all.ids.end(), std::ranges::find(all.ids, std::string("220")));
        EXPECT_GE(known.scored, 3);
        EXPECT_LT(known.scored, 1500);
      }
    }
  }
}

// What one query examines for a later step is missing to the one beside it, which may then
// not find what it found with the first. The list is as it is without knowing that.
TEST_F(TypoToleranceTest, laterStepWithLessAllowance) {
  Oracle::Query q{.places = {{"sumner", 0}, {"garden", 1}}, .fields = {{.name = "body_w"}}};
  Oracle::Query other{.places = {{"wintre", 0}, {"other", 1}}, .fields = {{.name = "body_w"}}, .minMatch = 1};
  Typed typed(q, rules()), beside(other, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch), besideQuery(beside.words, other.tie, other.minMatch);
  numbered = {&query, &besideQuery};
  auto cleaner = scope_guard([] { numbered.clear(); });
  SearchOverridesGuard guard(TopDocsReq::forgetFirstDocsForTests);
  size_t lost = 0, most = 0;
  std::set<std::string> last{"all"};
  for (int64_t allowance = 1; !last.empty() && allowance < 200; allowance++) {
    LuxirConfig config;
    config.search.multiterm_max_terms_examined = allowance;
    LuxirNode node(config);
    CollectionHelper limited(node, "limited");
    std::vector<Doc> indexed;
    for (const char* body : {"summer garden winter", "garden other", "summer garden other other other", "summer gardens other", "winter"}) {
      indexed.push_back(flatdoc("id", std::to_string(indexed.size()), "body_w", body));
    }
    ASSERT_TRUE(limited.indexAll(indexed, UpdateMessage::COMMIT).success);
    last.clear();
    for (const char* both : {R"({"numbered_typo":{"n":0,"threshold":10}},{"numbered_typo":{"n":1}})",
                             R"({"numbered_typo":{"n":1}},{"numbered_typo":{"n":0,"threshold":10}})"}) {
      for (int limit : {1, 10}) {
        std::vector<std::string> lists[2];
        for (bool known : {false, true}) {
          TopDocsReq::forgetFirstDocsForTests = !known;
          auto req = localReq(limited.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{{"boolean":{{"required":[{}]}}}},"limit":{},"fields":["id"]}})", both, limit),
                            req->rawRequest(), req->mr);
          req->collection("limited").execute(false);
          ASSERT_OK(req);
          const auto& list = *req->docList();
          if (list.row_count > 0) {
            for (auto id : std::get<api::ColStr>(list.columns.at("id").kind).v) lists[known].emplace_back(id);
          }
          std::vector<std::string> warnings;
          for (const auto& warning : req->responses.back()->proto.warnings) warnings.emplace_back(warning.message);
          last.insert(warnings.begin(), warnings.end());
          most = std::max(most, warnings.size());
          std::ranges::sort(warnings);
          EXPECT_TRUE(std::ranges::adjacent_find(warnings) == warnings.end());
          if (limit < 10 || !known) continue;
          for (segdoc doc : stepOf(*req).first.value()) lost += !std::ranges::contains(lists[known], std::to_string(doc.docId()));
        }
        EXPECT_EQ(lists[0], lists[1]) << allowance << " " << both;
      }
    }
  }
  EXPECT_TRUE(last.empty());
  EXPECT_GT(lost, 0u);
  EXPECT_EQ(4u, most);  // one for each word
}

// When the rows of a list are put in order, a sub-operation may still run in another thread.
TEST_F(TypoToleranceTest, frontBesideSubOperations) {
  docs.resize(3);
  for (size_t i = 0; i < docs.size(); i++) {
    docs[i].fields["body_w"] = {{{i == 2 ? "sumer" : "summer", 0}, {"garden", 1}}};
    docs[i].fields["title_w"] = {{{"garden", 0}}};
  }
  indexDocs(3);
  ASSERT_GT(factorOf(2), factorOf(1));
  Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  // In the second step, the one of the title is in the list's thread. It waits until the other
  // one has found its terms, which then waits for the list.
  std::promise<void> expanded, listed;
  std::atomic<int> titles = 0, bodies = 0;
  auto waitFor = [](std::promise<void>& event) {
    EXPECT_EQ(std::future_status::ready, event.get_future().wait_for(std::chrono::seconds(20)));
    return nullptr;
  };
  Signal::listen("multiTermExpanded", [&](void* query, void*, void*) -> void* {
    bool title = ((MultiTermQuery*)query)->getField() == "title_w";
    if ((title ? titles : bodies)++ == 0) return nullptr;
    if (title) return waitFor(expanded);
    expanded.set_value();
    return waitFor(listed);
  });
  Signal::listen("topDocsSorted", [&](void*, void*, void*) -> void* {
    listed.set_value();
    return nullptr;
  });
  auto cleaner = scope_guard([] { Signal::clear(); });
  SkipStatsScope stats;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"rescore":{"query":{"numbered_typo":{"n":0,"threshold":10}},"expr":"factor_i"}},"limit":10,"fields":["id"],"ops":{
      "a":{"query_facet":{"buckets":{"all":"title_w:gar*"}}},"b":{"query_facet":{"buckets":{"all":"body_w:gar*"}}}}})", req->rawRequest(), req->mr);
  req->collection("main").execute(-1);
  numbered.clear();
  ASSERT_OK(req);
  EXPECT_EQ(2, stepOf(*req).step + 1);
  EXPECT_EQ(3, req->docList()->ops.at("b")->facetResult()->counts[0]);
}

// Finding similar terms is what a list does not pay for while its first step is enough. If
// it is not, that is paid for once.
TEST_F(TypoToleranceTest, workOfSteps) {
  docs.resize(3000);
  for (size_t i = 0; i < docs.size(); i++) {
    std::vector<const char*> text{i % 100 ? "sumer" : "summer", i % 100 == 0 ? "garden" : i % 3 ? "gardens" : "other"};
    auto& value = docs[i].fields["body_w"].emplace_back();
    for (const char* word : text) value.push_back({word, (int32_t)value.size()});
  }
  indexUncached(1000);  // The query cache would keep what is found for each word.
  Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}, {"garden", 2}}, .fields = {{.name = "body_w"}}, .lengths = std::pair(5, 9)};
  struct Work {
    int32_t step;
    int64_t examined, scored, front;
  };
  auto run = [&](size_t places, int below, const char* more = "") {
    auto part = q;
    part.places.resize(places);
    Typed typed(part, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered = {&query};
    auto cleaner = scope_guard([] { numbered.clear(); });
    SkipStatsScope stats;
    auto req = localReq(helper.getSearchEngine());
    std::string json = std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":{{"numbered_typo":{{"n":0{}}}}},"limit":10,"count_limit":-1}}}}{}}}}})",
                                   below ? std::format(R"(,"threshold":{})", below) : "", more);
    EXPECT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, json), req->mr)) << json;
    req->collection("main").execute(false);
    EXPECT_OK(req);
    return Work{stepOf(*req).step, SkipStats::typoTermsExamined, SkipStats::typoDocsScored, SkipStats::typoFrontDocsScored};
  };
  Work fixed = run(2, 0), first = run(2, 30), second = run(2, 31);
  EXPECT_GT(fixed.examined, 0);
  EXPECT_EQ(0, first.step);
  EXPECT_EQ(0, first.examined);
  EXPECT_EQ(0, first.front);
  EXPECT_LE(first.scored, 30);
  EXPECT_EQ(1, second.step);
  EXPECT_EQ(fixed.examined, second.examined);
  // The third step finds nothing similar that the second did not.
  Work third = run(3, 5000);
  EXPECT_EQ(2, third.step);
  EXPECT_EQ(run(3, 0).examined, third.examined);
  // Nor does a list pay for the one beside it.
  Work both = run(2, 30, R"(,"r":{"top_docs":{"query":{"numbered_typo":{"n":0,"threshold":31}},"limit":10}})");
  EXPECT_EQ(0, both.step);
  EXPECT_EQ(second.examined, both.examined);
}

// Only a query that relaxes has steps, and one that relaxes below no number has the first.
TEST_F(TypoToleranceTest, stepsOnlyIfAskedFor) {
  std::vector<Doc> indexed;
  for (const char* body : {"summer garden", "sumer garden", "summer"}) {
    indexed.push_back(flatdoc("id", std::to_string(indexed.size()), "body_w", body));
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT).success);
  Oracle::Query q{.places = {{"summer", 0}, {"garden", 1}}, .fields = {{.name = "body_w"}}};
  Typed typed(q, rules());
  TypoQuery query(typed.words, q.tie, q.minMatch);
  numbered = {&query};
  auto cleaner = scope_guard([] { numbered.clear(); });
  struct Case { const char* relax; std::vector<std::string> list; int32_t steps; std::vector<std::string> filter; };
  for (const auto& [relax, list, steps, filter] : {
           Case{"", {"0", "1"}, 0, {"0", "1"}}, {R"(,"threshold":0)", {"0"}, 0, {"0"}}, {R"(,"threshold":1)", {"0"}, 1, {"0", "1"}},
           {R"(,"threshold":20,"max_missing":0)", {"0", "1"}, 2, {"0", "1"}}, {R"(,"threshold":20)", {"0", "1", "2"}, 2, {"0", "1"}}}) {
    SCOPED_TRACE(relax);
    std::string typo = std::format(R"({{"numbered_typo":{{"n":0{}}}}})", relax);
    for (bool filters : {false, true}) {
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest((filters ? R"({"filter":[)" + typo + "]" : R"({"query":)" + typo) + R"(,"fields":["id"]})", req->rawRequest(), req->mr);
      auto notes = helper.getSearchEngine().explain(req->collection("main").rawRequest(), {}).notes;
      EXPECT_EQ(filters && steps > 0, std::ranges::any_of(notes, [](const auto& note) { return note.contains("only all words with any correction"); }));
      req->execute(false);
      ASSERT_OK(req);
      auto found = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
      std::vector<std::string> ids(found.begin(), found.end());
      std::ranges::sort(ids);
      EXPECT_EQ(filters ? filter : list, ids);
      EXPECT_EQ(!filters && steps > 0, stepOf(*req).takers > 0);
      EXPECT_EQ(filters ? 0 : std::max(steps - 1, 0), stepOf(*req).step);
    }
  }
  for (auto [relax, error] : {std::pair(R"(,"threshold":-1)", "relax.typos_below"), {R"(,"threshold":20,"max_missing":3)", "relax.max_missing"}}) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"numbered_typo":{{"n":0{}}}}}}})", relax), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    EXPECT_TRUE(req->errorMsg().contains(error)) << req->errorMsg();
  }
}

// The time grows as the text does, and not faster.
// What is typed into instant_query, with names, signs, quotes, parentheses and pipes around
// the words that a document may lack, against a reference for each part.
TEST_F(TypoToleranceTest, typedTextInSteps) {
  static constexpr std::string_view WORDS[] = {
      "garden", "summer", "gardens", "winter", "market", "summergarden", "sumer", "winters", "marked", "gardenmarket", "red",
      "bed", "harvest", "wintre", "harvests", "sumner"};
  static constexpr std::string_view INPUT[] = {
      "garden", "summer", "winter", "market", "sumer", "red", "harvest", "gardn", "wintr", "harvset", "markets", "bed"};
  using enum Oracle::Reading;
  std::array<size_t, 3> settled = {};  // lists by their last step
  size_t inFront = 0;  // lists where a document with a better score lacks a word
  size_t beside = 0;   // those that need more than the words that can be missing
  size_t optional = 0;  // texts with a word that can be missing between its neighbors
  for (int round = 0; round < 9; round++) {
    docs.assign((1 + (size_t)round % 3) * 80, {});
    for (auto& doc : docs) {
      doc.deleted = rng() % 8 == 0;
      for (auto field : {"title_w", "body_w"}) {
        auto& value = doc.fields[field].emplace_back();
        for (size_t n = 1 + rng() % 5; n > 0; n--) {
          value.push_back({std::string(WORDS[std::min(rng() % std::size(WORDS), rng() % std::size(WORDS))]), (int32_t)value.size()});
        }
      }
    }
    indexDocs(80);
    auto has = [&](size_t doc, const std::vector<std::string>& text) {
      return std::ranges::any_of(docs[doc].fields, [&](const auto& field) {
        return !std::ranges::search(field.second[0], text, {}, &Oracle::Token::text).empty();
      });
    };
    for (int i = 0; i < 80; i++) {
      std::string settings;
      Oracle::Query plain{.fields = {{.name = "title_w", .weight = 2}, {.name = "body_w"}}, .tie = 0.25f};
      if (auto typos = rng() % 4; typos == 0) {
        settings = R"(,"typos":false,"spacing":false)";
        plain.loosest = TYPED;
        plain.replaceMissing = false;
      } else if (typos == 1) {
        settings = R"(,"typos":[4,7])";
        plain.lengths = {4, 7};
      }
      bool popular = rng() % 2;  // enough to outweigh a word
      if (popular) settings += R"(,"popularity":{"field":"factor_i","reference":8,"strength":40})";

      auto place = [](Oracle::Query& query, const std::string& word, bool needed = false, bool follows = false) {
        if (!query.places.empty()) query.places.back().next = follows ? Oracle::Link::SPACE : Oracle::Link::BARRIER;
        query.places.push_back({.word = word, .position = (int32_t)query.places.size(), .needed = needed});
      };
      auto words = plain, titles = plain;  // what the whole input requires
      titles.fields.pop_back();
      std::vector<Oracle::Query> leaves;  // and what other queries of words
      std::vector<std::vector<std::string>> phrases, excluded;
      bool filtered = false, follows = false;  // the unit before is of `words`, with a space behind it
      std::string q;
      std::vector<std::string> left(std::begin(INPUT), std::end(INPUT));
      std::ranges::shuffle(left, rng);
      for (size_t units = 1 + rng() % 5; units > 0; units--) {
        std::string a = left.back(), b = left[left.size() - 2];
        left.resize(left.size() - 2);
        bool followed = std::exchange(follows, false);
        auto kind = rng() % 24;
        if (kind == 0 && q.empty()) kind = 1;  // a '-' at the very beginning is part of the word
        switch (kind) {
          case 0: q += "-" + a; excluded.push_back({a}); break;
          case 1: q += "+" + a; place(words, a, true); follows = true; break;
          case 2: q += "by:" + a; place(words, a, true); follows = true; break;
          case 3: q += "in:" + a; place(titles, a); break;
          case 4: q += "kind:x"; filtered = true; break;
          case 5: q += std::format("\"{} {}\"", a, b); phrases.push_back({a, b}); break;
          case 6: case 7: {
            q += std::format("{} | {}", a, b);
            auto& either = leaves.emplace_back(plain);
            either.minMatch = 1;
            place(either, a);
            place(either, b);
            break;
          }
          case 8: {
            q += std::format("+({} {})", a, b);
            auto& both = leaves.emplace_back(plain);
            place(both, a);
            place(both, b, false, true);
            break;
          }
          case 9:
            q += std::format("({} {})", a, b);
            place(words, a, false, followed);
            place(words, b, false, true);
            follows = true;
            break;
          default: q += a; place(words, a, false, followed); follows = true;
        }
        q += " ";
      }
      if (!titles.places.empty()) leaves.push_back(titles);
      // One of the words that are between two others can be missing there.
      if (words.places.size() > 2 && rng() % 2) {
        auto at = words.places.begin() + 1 + (ptrdiff_t)(rng() % (words.places.size() - 2));
        at->between = !at->needed && at[-1].next == Oracle::Link::SPACE && at->next == Oracle::Link::SPACE;
        settings += std::format(R"(,"optional_between":["{}"])", at->word);
        optional += at->between;
      }
      if (rng() % 3 == 0) {
        settings += R"(,"factors":{"missing":1})";
        words.factors.lacking = {1, 1, 1};
      }
      bool hasOtherScoringMatch = !leaves.empty() || !phrases.empty();
      size_t others = leaves.size() + phrases.size() + filtered + excluded.size();
      if (!words.places.empty()) leaves.push_back(words);
      auto needed = (int32_t)std::ranges::count_if(words.places, &Oracle::Place::needed);
      int32_t missing = std::array{0, 1, 2, 2}[rng() % 4];
      auto places = (int32_t)words.places.size();
      int32_t mayLack = std::clamp(places - std::max(needed, hasOtherScoringMatch ? 0 : 1), 0, missing);
      const bool goesOn[] = {!leaves.empty() && (plain.loosest == CORRECTED || mayLack > 0), mayLack > 1, false};
      int64_t below = std::array{0, 1, 10, 40, 500, 500}[rng() % 6];
      std::string relax = std::format(R"(,"relax":{{"typos_below":{},"missing_below":{},"max_missing":{}}})", below, below, missing);
      SCOPED_TRACE(std::format("round {}: {}{}{}", round, q, settings, relax));

      auto run = [&](std::string_view text, const std::string& settings, int limit) {
        auto req = localReq(helper.getSearchEngine());
        auto& top = req->collection("main").topDocs("q").fields({"id"}).getScores().limit(limit);
        std::string error;
        EXPECT_TRUE(api::read_json(top.rawQuery(), std::format(R"({{"instant_query":{{"fields":["title_w^2","body_w"],"prefix":false,"proximity":false,"tie":0.25,
            "qualifiers":{{"by":{{"fields":["title_w^2","body_w"]}},"in":{{"fields":["title_w^2"]}},"kind":{{"fields":["cat_s"],"filter":true}}}}{}}}}})",
            settings), top.mr(), &error)) << error;
        std::get<api::InstantQuery>(top.rawQuery().kind).q = build::arenaStr(top.mr(), text);
        req->execute(false);
        EXPECT_TRUE(req->ok()) << req->errorMsg();
        return req;
      };
      auto rowsOf = [](const LocalReqHandle& req) {
        std::vector<std::pair<size_t, float>> rows;
        for (const auto* batch : req->responses) {
          const auto* list = batch->proto.ops.at("q")->docList();
          if (list->row_count == 0) continue;
          const auto& ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
          const auto& scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
          for (size_t r = 0; r < ids.size(); r++) rows.emplace_back(std::stoul(std::string(ids[r])), scores[r]);
        }
        return rows;
      };

      std::map<size_t, Hit> asked;  // what the parts without steps find
      for (size_t doc = 0; doc < docs.size(); doc++) {
        if (docs[doc].deleted || (filtered && doc % 3 != 0)) continue;
        if (std::ranges::any_of(excluded, [&](const auto& text) { return has(doc, text); })) continue;
        if (!std::ranges::all_of(phrases, [&](const auto& text) { return has(doc, text); })) continue;
        asked[doc] = {doc, leaves.empty() && phrases.empty() ? 1.0f : 0.0f, 0};
      }
      for (const auto& phrase : phrases) {
        for (auto [doc, score] : rowsOf(run(std::format("\"{} {}\"", phrase[0], phrase[1]), "", -1))) {
          if (auto hit = asked.find(doc); hit != asked.end()) hit->second.score += score;
        }
      }
      auto ofStep = [&](int32_t step, bool foundNone = false) {
        auto hits = asked;
        for (size_t l = 0; l < leaves.size(); l++) {
          auto leaf = leaves[l];
          leaf.foundNone = foundNone;
          if (step == 0) leaf.loosest = std::min(leaf.loosest, SPACING);
          bool lacks = l + 1 == leaves.size() && !words.places.empty();
          if (lacks) leaf.omissions = std::min(step, mayLack);
          Oracle oracle(docs, leaf);
          std::erase_if(hits, [&](auto& entry) {
            auto match = oracle.match((int32_t)entry.first);
            if (!match) {
              if (!lacks || leaf.omissions < places) return true;
              entry.second.lacks = places;
              return false;
            }
            entry.second.score += match->score;
            if (lacks) entry.second.lacks = match->lacks;
            return false;
          });
        }
        for (auto& [doc, hit] : hits) {
          if (popular) hit.score *= (float)(1 + 40 * std::log1p((double)factorOf(doc)) / std::log1p(8.0));
        }
        return hits;
      };
      const auto first = ofStep(0);
      auto hits = first;
      int32_t step = 0;
      while (goesOn[step] && (int64_t)hits.size() < below) hits = ofStep(++step, first.empty());
      settled[(size_t)step]++;

      auto req = run(q, settings + relax, -1);
      ASSERT_EQ(step, stepOf(*req).step);
      auto rows = rowsOf(req);
      ASSERT_EQ(hits.size(), rows.size());
      // The documents of the first step hold the line that those lacking a word are behind.
      std::vector<Hit> expected;
      for (auto [doc, score] : rows) {
        ASSERT_TRUE(hits.contains(doc)) << doc;
        ASSERT_NEAR(hits[doc].score, score, 1e-5f * score) << doc;
        expected.push_back({doc, score, hits[doc].lacks, first.contains(doc)});
      }
      rank(expected, {});
      for (size_t r = 0; r < rows.size(); r++) ASSERT_EQ(expected[r].doc, rows[r].first) << r;
      bool moved = !std::ranges::is_sorted(rows, std::greater<>(), &std::pair<size_t, float>::second);
      inFront += moved;
      beside += moved && others > 0;
      rows.resize(std::min<size_t>(rows.size(), 5));
      ASSERT_EQ(rows, rowsOf(run(q, settings + relax, 5)));
    }
  }
  for (size_t of : settled) EXPECT_GT(of, 20u);
  EXPECT_GT(inFront, 5u);
  EXPECT_GT(beside, 1u);
  EXPECT_GT(optional, 20u);
}

// The rule of lineOfTheFirstStep for typed text, whether its words are in one query or in several.
TEST_F(TypoToleranceTest, lineInOtherLists) {
  // Only 0 is in the first step, and not the first of its brand; 1 and 4 have all words too.
  struct Row { const char* body; int points, brand; };
  const Row rows[] = {{"camera red bag", 5, 1}, {"camra red bag", 3, 3}, {"camera red", 12, 2},
                      {"camera bag", 7, 3}, {"camra red bag", 10, 1}, {"camera bag", 2, 2}};
  std::vector<Doc> indexed;
  for (auto [body, points, brand] : rows) {
    indexed.push_back(flatdoc("id", std::to_string(indexed.size()), "body_w", body, "points_i", points, "brand_i", brand));
  }
  const std::pair<std::string, std::string> cases[] = {
    {"402315", ""},
    {"40231", R"("min_score":3,)"},
    {"243", R"("min_score":6,)"},  // the first step has none
    {"014532", R"("sort":"points_i asc",)"},
    {"104532", R"("sort":["_missing_","points_i"],)"},
    {"510342", R"("sort":["points_i","_missing_"],)"},
    {"0432", R"("sort":"points_i asc","min_score":5,)"},
    {"423", R"("collapse":"brand_i",)"},
    {"015", R"("sort":"points_i asc","collapse":"brand_i",)"},
    {"243", R"("collapse":"brand_i","min_score":6,)"},
  };
  for (size_t segments : {1, 2}) {
    helper.clear();
    for (size_t n = 0, each = indexed.size() / segments; n < segments; n++) {
      ASSERT_TRUE(helper.indexAll(std::span(indexed).subspan(n * each, each), UpdateMessage::COMMIT).success);
    }
    for (auto q : {"camera red bag", "(camera) red bag", "camera | winter red bag"}) {
      for (const auto& [ids, settings] : cases) {
        for (size_t limit = 1; limit <= ids.size() + 1; limit++) {
          SCOPED_TRACE(std::format("{}, {}limit {}, {} segments", q, settings, limit, segments));
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{{"rescore":{{"query":{{"instant_query":{{"q":"{}","fields":["body_w"],"prefix":false}}}},"expr":"points_i"}}}},)"
                                        R"("fields":["id"],{}"limit":{}}})", q, settings, limit), req->rawRequest(), req->mr);
          req->collection("main").execute(false);
          ASSERT_OK(req);
          std::string found;
          for (const auto& doc : req->getDocs()) found += std::get<std::string>(*find(doc, "id"));
          EXPECT_EQ(ids.substr(0, limit), found);
        }
      }
    }
  }
}

TEST_F(TypoToleranceTest, longText) {
  docs = {{.fields = {{"body_w", {{{"blade", 0}, {"runner", 1}}}}}}};
  indexDocs(1);
  auto timeOf = [&](size_t places) {
    Oracle::Query q{.fields = {{.name = "body_w"}}};
    for (size_t p = 0; p < places; p++) q.places.push_back({"blade", (int32_t)p});
    Typed typed(q, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch, 1);
    auto best = std::chrono::steady_clock::duration::max();
    for (int i = 0; i < 3; i++) {
      auto start = std::chrono::steady_clock::now();
      MemPool pool;
      Query::Context context(pool, *reader);
      EXPECT_EQ(1u, matchesOf(*query.createWeight(context, Query::NEED_SCORES), reader->segments()[0]).first.size());
      best = std::min(best, std::chrono::steady_clock::now() - start);
    }
    return std::chrono::duration<double>(best).count();
  };
  EXPECT_LT(timeOf(100000), 20 * timeOf(10000));
}

// With a count and without, with a filter, in one thread and several.
TEST_F(TypoToleranceTest, topHits) {
  indexFormsInPlaces();
  int64_t passedOver[2] = {};
  for (auto [text, minMatch] : {std::pair("summer winter", 0), {"sumer", 0}, {"summerwinter", 0}, {"winter garden summer", 0},
                                {"winter garden summer", 1}, {"winter garden summer", 2}}) {
    Oracle::Query q{.fields = {{.name = "title_w", .weight = 3}, {.name = "body_w"}}, .tie = rng() % 2 ? 0.0f : 0.3f,
                    .minMatch = minMatch};
    for (auto word : std::views::split(std::string_view(text), ' ')) {
      q.places.push_back({std::string(std::string_view(word)), (int32_t)q.places.size()});
    }
    Typed typed(q, rules());
    TypoQuery query(typed.words, q.tie, q.minMatch);
    numbered.push_back(&query);
    std::vector<std::pair<float, size_t>> all;  // by score, then document
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* weight = query.createWeight(context, Query::NEED_SCORES);
    size_t base = 0;
    for (auto& segment : reader->segments()) {
      auto [found, scores] = matchesOf(*weight, segment);
      checkFloors(*weight, segment, found, scores);
      checkLimits(*weight, segment, found, scores);
      if (HasFailure()) return;
      for (size_t m = 0; m < found.size(); m++) {
        size_t doc = base + (size_t)found[m];
        if (!docs[doc].deleted) all.push_back({-scores[m], doc});
      }
      base += (size_t)segment.maxDoc();
    }
    std::ranges::sort(all);
    std::string typo = std::format(R"({{"numbered_typo":{{"n":{}}}}})", numbered.size() - 1);
    SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
    for (int i = 0; i < 72; i++) {
      TypoQuery::lookAheadForTests = i / 36;
      bool filtered = i % 2, parallel = i / 2 % 2;
      int limit = std::array{1, 10, 100}[(size_t)i / 4 % 3], countLimit = std::array{0, 5, -1}[(size_t)i / 12 % 3];
      SCOPED_TRACE(std::format("{} of {}: filtered {} parallel {} limit {} count {}", text, minMatch, filtered, parallel,
                               limit, countLimit));
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(
          R"({{"query":{},"limit":{},"count_limit":{},"get_scores":true,"fields":["id"]}})",
          filtered ? std::format(R"({{"boolean":{{"required":[{}],"filter":["cat_s:x"]}}}})", typo) : typo,
          limit, countLimit), req->rawRequest(), req->mr);
      std::optional<SkipStatsScope> stats;
      if (!parallel) stats.emplace();
      req->collection("main").execute(parallel);
      ASSERT_OK(req);
      if (stats) {
        passedOver[filtered] += SkipStats::typoDocsPassedOver;
      }
      auto expected = all;
      if (filtered) std::erase_if(expected, [](const auto& e) { return e.second % 3 != 0; });  // see indexDocs
      if (countLimit == -1) {
        EXPECT_EQ((int64_t)expected.size(), req->getMatchCount());
      }
      const auto& hits = *req->docList();
      ASSERT_EQ(std::min(expected.size(), (size_t)limit), (size_t)hits.row_count);
      if (hits.row_count == 0) continue;
      auto ids = std::get<api::ColStr>(hits.columns.at("id").kind).v;
      auto scores = std::get<api::ColFloat>(hits.columns.at("_score_").kind).v;
      for (size_t h = 0; h < ids.size(); h++) {
        ASSERT_EQ(std::to_string(expected[h].second), ids[h]) << h;
        EXPECT_EQ(-expected[h].first, scores[h]) << h;
      }
    }
  }
  EXPECT_GT(passedOver[0], 0);
  EXPECT_GT(passedOver[1], 0);
  numbered.clear();
}

// Under other queries, which may ask for less than what is due next, and pass a
// floor on: the first hits are those of all hits. Always looking ahead meets more
// of these cases than it pays for.
TEST_F(TypoToleranceTest, topHitsBesideOtherClauses) {
  static constexpr std::string_view BESIDE_REQUIRED = R"({"boolean":{"required":[B],"optional":[A]}})";
  static constexpr std::string_view FORMS[] = {
    R"({"boolean":{"optional":[A,B]}})", R"({"boolean":{"optional":[B,A]}})", R"({"boolean":{"required":[A],"optional":[B]}})",
    BESIDE_REQUIRED, R"({"boolean":{"required":[A,B]}})",
    R"({"boolean":{"required":[A],"filter":[B]}})", R"({"boolean":{"required":[A],"prohibited":[B]}})",
    R"({"dis_max":{"queries":[A,B]}})", R"({"dis_max":{"queries":[B,A],"tie":0.3}})",
    R"({"rescore":{"query":A,"expr":"(1 + factor_i) * score"}})",
    R"({"boolean":{"required":[{"rescore":{"query":A,"expr":"(1 + factor_i) * score","min_score":3}}],"prohibited":[B]}})"};
  static constexpr std::string_view OTHERS[] = {
    R"({"match":{"title_w":"garden"}})", R"({"match":{"body_w":"summer"}})", R"({"match":{"title_w":"other"}})", R"({"match":{"cat_s":"x"}})",
    R"({"numbered_typo":{"n":0}})"};
  indexFormsInPlaces(true);
  const std::array settings{api::FieldProximity{.start = 0.25f, .whole = 0.25f, .completions = true}, api::FieldProximity{}};
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests);
  struct Asked {
    Oracle::Query q;
    Typed typed;
    Geometry geometry;
    TypedProximity proximity;
    TypoQuery query;

    Asked(Oracle::Query asked, std::span<const api::FieldProximity> settings)
        : q(std::move(asked)), typed(q, rules()), geometry(q, typed.written), proximity{.weight = q.closeness, .fields = settings},
          query(typed.words, q.tie, 0, 0, nullptr, q.closeness > 0.0f ? &geometry.layout : nullptr,
                q.closeness > 0.0f ? &proximity : nullptr) {}
  };
  auto ask = [&](std::string_view text, bool close) {
    Oracle::Query q{.fields = {{.name = "title_w", .weight = 3}, {.name = "body_w"}}, .tie = 0.3f};
    for (auto word : std::views::split(text, ' ')) q.places.push_back({std::string(std::string_view(word)), (int32_t)q.places.size()});
    if (close) proximityFields(q);
    return q;
  };
  Asked beside(ask("wintr", true), settings);
  int64_t passedOver = 0;
  for (int i = 0; i < 120; i++) {
    std::string_view text = std::array{"summer winter", "sumer", "summerwinter"}[(size_t)i % 3];
    Asked asked(ask(text, i / 3 % 2 == 0), settings);
    numbered = {&beside.query, &asked.query};
    std::string json = R"({"numbered_typo":{"n":1}})";
    for (size_t depth = 1 + rng() % 3; depth > 0; depth--) {
      std::string outer(FORMS[rng() % std::size(FORMS)]);
      // Optional clauses under an optional one, beside a required one: whatever they
      // are, the order in which their scores are added up depends on the limit.
      if (outer == BESIDE_REQUIRED && json.starts_with(FORMS[0].substr(0, FORMS[0].find('A')))) continue;
      if (size_t at = outer.find('B'); at != outer.npos) outer.replace(at, 1, OTHERS[rng() % std::size(OTHERS)]);
      json = outer.replace(outer.find('A'), 1, json);
    }
    auto run = [&](int limit, bool counted, bool parallel) {
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(std::format(R"({{"query":{},"limit":{},"count_limit":{},"get_scores":true,"fields":["id"]}})", json,
                                    limit, counted ? -1 : 0), req->rawRequest(), req->mr);
      req->collection("main").execute(parallel);
      std::vector<std::pair<std::string, float>> out;
      EXPECT_OK(req);
      if (!req->ok()) return std::pair(out, (int64_t)-2);
      for (const auto* response : req->responses) {
        const auto& hits = *(*response->proto.ops.find("q"))->docList();
        if (hits.row_count == 0) continue;
        auto ids = std::get<api::ColStr>(hits.columns.at("id").kind).v;
        auto scores = std::get<api::ColFloat>(hits.columns.at("_score_").kind).v;
        for (size_t h = 0; h < ids.size(); h++) out.emplace_back(ids[h], scores[h]);
      }
      return std::pair(out, counted ? req->getMatchCount() : -1);
    };
    TypoQuery::lookAheadForTests = false;
    auto [all, count] = run((int)docs.size(), true, false);
    ASSERT_EQ((int64_t)all.size(), count);
    for (int n = 0; n < 12; n++) {
      TypoQuery::lookAheadForTests = n % 2;
      size_t limit = std::array{1, 10, 100}[(size_t)n / 2 % 3];
      bool counted = rng() % 4 == 0, parallel = n >= 6;
      SCOPED_TRACE(std::format("{} in {}: look {} limit {} counted {} parallel {}", text, json, n % 2, limit, counted, parallel));
      std::optional<SkipStatsScope> stats;
      if (!parallel) stats.emplace();
      auto [top, found] = run((int)limit, counted, parallel);
      if (stats) passedOver += SkipStats::typoDocsPassedOver;
      EXPECT_EQ(counted ? count : -1, found);
      ASSERT_EQ(std::min(all.size(), limit), top.size());
      for (size_t h = 0; h < top.size(); h++) ASSERT_EQ(all[h], top[h]) << h;
    }
  }
  EXPECT_GT(passedOver, 0);
  numbered.clear();
}

// Beside many rare words under a word that leads or is everywhere: they are
// counted together, window by window, and which of them have documents changes.
TEST_F(TypoToleranceTest, oneOfManyAlternatives) {
  constexpr int32_t WINDOW = DocsEnumMeta::L1_DOCS, WORDS = 40;
  std::vector<Doc> indexed;
  for (int32_t doc = 0; doc < 6 * WINDOW; doc++) {
    int32_t window = doc / WINDOW, word = doc % 97;
    std::string text = doc % 61 == 0 ? "all rare" : "all";
    if (word <= WORDS && (window % 2 == 0 || word % 20 == window / 2)) {
      text += word < WORDS ? std::format(" w{}", word) : doc % 2 ? " summer" : " sumer";
    }
    indexed.push_back(flatdoc("id", std::to_string(doc), "body_w", text));
  }
  ASSERT_TRUE(helper.indexAll(indexed, UpdateMessage::COMMIT, 1).success);
  reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& segment = reader->segments()[0];

  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Field> fields{{"body_w"}};
  std::vector<TypedWords::Word> words{{"summer"}};
  TypoQuery typo({places, fields, words}, 0.0f, 0);
  std::vector<std::string> names;
  for (int32_t w = 0; w < WORDS; w++) names.push_back(std::format("w{}", w));
  std::deque<TermQuery> terms;
  std::vector<Query*> alternatives{&typo};
  for (const auto& name : names) alternatives.push_back(&terms.emplace_back("body_w", name));
  BooleanQuery any({}, alternatives, {}, {});
  for (const char* word : {"rare", "all"}) {
    for (bool excluded : {false, true}) {
      SCOPED_TRACE(std::format("{} {}", word, excluded));
      TermQuery lead("body_w", word);
      std::vector<Query*> required{&lead}, prohibited;
      (excluded ? prohibited : required).push_back(&any);
      BooleanQuery query(required, {}, prohibited, {});
      MemPool pool;
      Query::Context context(pool, *reader);
      auto* weight = query.createWeight(context, 0);
      int64_t pulled = 0, counted = 0;
      auto* scorer = weight->createScorer(pool, segment);
      while (scorer->next() != PostingsReader::END) pulled++;
      auto* bulk = weight->scorerSupplier(pool, segment)->bulkScorer(pool);
      ASSERT_NE(nullptr, bulk);
      SkipStatsScope stats;
      for (int32_t doc = 0; doc < segment.maxDoc();) {
        doc = bulk->countNextWindow(counted, nullptr, nullptr, doc, segment.maxDoc());
      }
      EXPECT_GT(pulled, 0);
      EXPECT_EQ(pulled, counted);
      EXPECT_TRUE(excluded || SkipStats::conjDisjGroupCountWindows > 0);
    }
  }
}

TEST_F(TypoToleranceTest, refusesWhatLowersScores) {
  indexTitlesAndBodies();
  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Word> words{{"summer"}};
  auto validate = [&](float tie, float weight) {
    std::vector<TypedWords::Field> fields{{"body_w", weight}};
    MemPool pool;
    Query::Context context(pool, *reader);
    TypoQuery({places, fields, words}, tie, 0).validateLogical(context.planningContext());
  };
  constexpr float NONE = std::numeric_limits<float>::quiet_NaN();
  for (auto [tie, weight] : {std::pair(0.0f, 0.0f), {1.0f, 2.0f}}) EXPECT_NO_THROW(validate(tie, weight));
  for (auto [tie, weight] : {std::pair(-0.1f, 1.0f), {1.1f, 1.0f}, {NONE, 1.0f}, {0.0f, -1.0f}, {0.0f, NONE}}) {
    EXPECT_THROW(validate(tie, weight), std::invalid_argument) << tie << " " << weight;
  }
}

// Each field is scored for the forms and spellings of its own group.
TEST_F(TypoToleranceTest, scoresOfOtherForms) {
  indexTitlesAndBodies();
  std::vector<TypedWords::Place> places(1);
  std::vector<TypedWords::Field> fields{{"title_w", 1.0f, 0}, {"body_w", 1.0f, 1}};
  auto scores = [&](std::string query) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{},"get_scores":true,"fields":["id"]}})", query), req->rawRequest(), req->mr);
    req->collection("main").execute();
    EXPECT_OK(req);
    std::map<std::string, float> out;
    const auto& hits = *req->docList();
    for (size_t h = 0; h < (size_t)hits.row_count; h++) {
      out[std::string(std::get<api::ColStr>(hits.columns.at("id").kind).v[h])] =
          std::get<api::ColFloat>(hits.columns.at("_score_").kind).v[h];
    }
    return out;
  };
  auto same = [&](std::string_view title, std::string_view body, std::string byHand, size_t found) {
    std::vector<TypedWords::Word> words{{title, 0}, {body, 1}};
    TypoQuery query({places, fields, words}, 0.0f, 0);
    numbered = {&query};
    auto expected = scores(byHand);
    auto actual = scores(R"({"numbered_typo":{"n":0}})");
    numbered.clear();
    EXPECT_EQ(found, actual.size());
    ASSERT_EQ(expected.size(), actual.size());
    for (const auto& [id, score] : expected) EXPECT_FLOAT_EQ(score, actual[id]) << id;
  };
  // As typed, by a mark at 1/2, and by corrections at 1/5.
  same("summer", "summers", R"({"dis_max":{"queries":[
      {"match":{"field":"body_w","val":"summers"}},
      {"boost":{"query":{"match":{"field":"body_w","val":"summer's"}},"boost":0.5}},
      {"boost":{"query":{"match":{"field":"title_w","val":"sumer"}},"boost":0.2}},
      {"boost":{"query":{"match":{"field":"body_w","val":"sumers"}},"boost":0.2}}]}})", 3);
  same("winter", "winters", R"({"dis_max":{"queries":[
      {"match":{"field":"title_w","val":"winter"}}, {"match":{"field":"body_w","val":"winters"}}]}})", 1);
}
