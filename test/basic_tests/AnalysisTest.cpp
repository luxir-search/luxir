// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <memory_resource>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <uni_algo/case.h>
#include <uni_algo/conv.h>
#include <uni_algo/norm.h>
#include <uni_algo/prop.h>
#include <uni_algo/ranges_word.h>
#include <uni_algo/script.h>

#include "luxir/analysis/Analyzer.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/schema/FieldType.h"
#include "test/LuxirTest.h"
#include "test/TestData.h"
#include "bench/ScientificText.h"

using namespace luxir;

namespace {

// String-in / tokens-out harness. Drains a stream over `val` and returns the
// emitted token texts. The positions vector (parallel) holds absolute positions
// derived from positionIncrement, for tests that care.
struct Analysis {
  std::vector<std::string> terms;
  std::vector<int> positions;
  std::vector<int> starts;  // startOffset per token (parallel to terms)
  std::vector<int> ends;    // endOffset per token
  std::vector<std::string> kinds;  // "wordClass/script" per token, through the readers
};

// Drive a raw stream (caller already wired the chain). `head` supplies the input.
Analysis analyze(Tokenizer& head, TokenStream& tail, std::string_view val) {
  head.setValue(val);
  Analysis out;
  Token& tok = head.getToken();
  int pos = -1;
  while (tail.incrementToken()) {
    pos += tok.positionIncrement;
    out.terms.emplace_back(tok.text);
    out.positions.push_back(pos);
    out.starts.push_back(tok.startOffset);
    out.ends.push_back(tok.endOffset);
    out.kinds.push_back(std::string(wordClassName(tok.wordClass())) + "/" + scriptName(tok.script()));
  }
  return out;
}

// Drive a full chain (TokenChain from createAnalyzer), honoring reset().
Analysis analyze(TokenChain& tc, std::string_view val) {
  tc.setValue(val);
  tc.reset();
  Analysis out;
  Token& tok = tc.getToken();
  int pos = -1;
  while (tc.tail->incrementToken()) {
    pos += tok.positionIncrement;
    out.terms.emplace_back(tok.text);
    out.positions.push_back(pos);
    out.starts.push_back(tok.startOffset);
    out.ends.push_back(tok.endOffset);
    out.kinds.push_back(std::string(wordClassName(tok.wordClass())) + "/" + scriptName(tok.script()));
  }
  return out;
}

}  // namespace

class AnalysisTest : public LuxirTest {};

TEST_F(AnalysisTest, englishPossessive) {
  TextFieldType ft("body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "keyword", {"english_possessive"});
  auto chain = ft.createAnalyzer("body");
  for (auto [input, expected] : {
         std::pair{"Winter's", "Winter"}, {"JAMES'S", "JAMES"},
         {"Winter\u2019s", "Winter"}, {"Winter\uFF07S", "Winter"},
         {"'s", ""}, {"\u2019S", ""}, {"\uFF07s", ""},
         {"it's", "it"}, {"don't", "don't"}, {"dogs'", "dogs'"},
         {"dogs\u2019", "dogs\u2019"},
         {"winter\u2018s", "winter\u2018s"},
         {"winter's's", "winter's"}, {"s", "s"}, {"'", "'"}}) {
    std::string source = input;
    auto out = analyze(*chain, source);
    EXPECT_EQ((std::vector<std::string>{expected}), out.terms) << input;
    EXPECT_EQ((std::vector<int>{0}), out.positions);
    EXPECT_EQ((std::vector<int>{0}), out.starts);
    EXPECT_EQ((std::vector<int>{(int) source.size()}), out.ends);
    EXPECT_EQ(input, source);
    EXPECT_EQ(source.data(), chain->getToken().text.data());
  }
  EXPECT_TRUE(analyze(*chain, "").terms.empty());
}

TEST_F(AnalysisTest, possessiveKstemConfigurationAndChainParity) {
  std::shared_ptr<const Analyzer> fused;
  {
    std::pmr::monotonic_buffer_resource arena;
    api::AnalyzerDef def;
    ASSERT_TRUE(api::read_json(def, R"({"tokenizer":"unicode_word","filters":["nfkc_cf","fold",
      {"name":"kstem","params":{"possessive":true}}]})", arena));
    fused = Analyzer::compile(def);
  } // factory owns its option, independent of the authored arena
  auto integrated = fused->createChain();
  std::unique_ptr<TokenChain> separate;
  {
    std::pmr::monotonic_buffer_resource arena;
    api::AnalyzerDef def;
    ASSERT_TRUE(api::read_json(def, R"({"tokenizer":"unicode_word","filters":["nfkc_cf","fold",
      "english_possessive",{"name":"kstem","params":{"possessive":false}}]})", arena));
    separate = Analyzer::compile(def)->createChain();
  }
  std::string source = "WINTER'S Tale American\u2019s PONIES\uFF07S winter\u2018s's";
  auto expected = analyze(*separate, source);
  auto actual = analyze(*integrated, source);
  EXPECT_EQ((std::vector<std::string>{"winter", "tale", "america", "pony", "winter's"}), actual.terms);
  EXPECT_EQ(expected.terms, actual.terms);
  EXPECT_EQ(expected.positions, actual.positions);
  EXPECT_EQ(expected.starts, actual.starts);
  EXPECT_EQ(expected.ends, actual.ends);
  for (auto* chain : {separate.get(), integrated.get()}) {
    std::string term = "AMERICAN'S";
    chain->normalizeTerm(term);
    EXPECT_EQ("american's", term); // neither strips nor stems multiterm literals
  }

  for (auto [params, expected] : {
         std::pair{"{}", "america"}, {R"({"possessive":true})", "america"},
         {R"({"possessive":false})", "american's"}}) {
    std::pmr::monotonic_buffer_resource arena;
    api::AnalyzerDef def;
    ASSERT_TRUE(api::read_json(def, std::string(R"({"filters":[{"name":"kstem","params":)") + params + "}]}", arena));
    auto chain = Analyzer::compile(def)->createChain();
    EXPECT_EQ((std::vector<std::string>{expected, "pony"}), analyze(*chain, "american's ponies").terms);
  }
  for (auto params : {R"({"possessive":"true"})", R"({"possessive":1})", R"({"possessive":null})",
                      R"({"possessive":[]})", R"({"possessive":{}})", R"({"unknown":true})"}) {
    std::pmr::monotonic_buffer_resource arena;
    api::AnalyzerDef def;
    ASSERT_TRUE(api::read_json(def, std::string(R"({"filters":[{"name":"kstem","params":)") + params + "}]}", arena));
    EXPECT_THROW(Analyzer::compile(def), std::invalid_argument) << params;
  }
}

TEST_F(AnalysisTest, kstemPreservesSourceOffsetsAndPositions) {
  TextFieldType ft("body", FieldType::INDEX_DOCS_FREQS_POSITIONS,
                   "unicode_word", {"nfkc_cf", "fold", "kstem"});
  auto chain = ft.createAnalyzer("body");
  std::string source = "PONIES aided Italians";
  auto out = analyze(*chain, source);
  EXPECT_EQ((std::vector<std::string>{"pony", "aid", "italy"}), out.terms);
  EXPECT_EQ((std::vector<int>{0, 1, 2}), out.positions);
  EXPECT_EQ((std::vector<int>{0, 7, 13}), out.starts);
  EXPECT_EQ((std::vector<int>{6, 12, 21}), out.ends);
  EXPECT_EQ("PONIES aided Italians", source);
  EXPECT_TRUE(analyze(*chain, "...").terms.empty());
  EXPECT_EQ((std::vector<std::string>{"canonical", "cafe", "\xe4\xb8\xad", "\xe6\x96\x87"}),
            analyze(*chain, "CANONIC CAF\xc3\x89S \xe4\xb8\xad\xe6\x96\x87").terms);

  std::string term = "PONIES";
  chain->normalizeTerm(term);
  EXPECT_EQ("ponies", term); // multiterm normalization folds without stemming
  EXPECT_EQ((std::vector<std::string>{"pony"}), analyze(*chain, "PONIES").terms);
  EXPECT_EQ((std::vector<std::string>{"america", "winter's"}),
            analyze(*chain, "AMERICAN'S winter's's").terms); // bare kstem removes one possessive
}

TEST_F(AnalysisTest, whitespaceBasic) {
  WhitespaceTokenizer tok;
  auto out = analyze(tok, tok, "the quick brown fox");
  EXPECT_EQ((std::vector<std::string>{"the", "quick", "brown", "fox"}), out.terms);
  EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), out.positions);
}

TEST_F(AnalysisTest, whitespaceCollapsesRuns) {
  WhitespaceTokenizer tok;
  // leading/trailing/internal runs of mixed whitespace produce no empty tokens
  auto out = analyze(tok, tok, "  a\t\tb \n c  ");
  EXPECT_EQ((std::vector<std::string>{"a", "b", "c"}), out.terms);
}

TEST_F(AnalysisTest, whitespaceEmptyAndAllSpace) {
  WhitespaceTokenizer tok;
  EXPECT_TRUE(analyze(tok, tok, "").terms.empty());
  EXPECT_TRUE(analyze(tok, tok, "   \t\n ").terms.empty());
}

TEST_F(AnalysisTest, keywordWholeInput) {
  KeywordTokenizer tok;
  auto out = analyze(tok, tok, "Hello World  ");
  EXPECT_EQ((std::vector<std::string>{"Hello World  "}), out.terms);
}

TEST_F(AnalysisTest, keywordEmptyEmitsNothing) {
  KeywordTokenizer tok;
  EXPECT_TRUE(analyze(tok, tok, "").terms.empty());
}

// --- Token offsets ----------------------------------------------------------

TEST_F(AnalysisTest, whitespaceOffsets) {
  WhitespaceTokenizer tok;
  //                              0123456789012345678
  auto out = analyze(tok, tok, "the quick brown fox");
  EXPECT_EQ((std::vector<int>{0, 4, 10, 16}), out.starts);
  EXPECT_EQ((std::vector<int>{3, 9, 15, 19}), out.ends);
}

// Leading/internal/trailing whitespace runs do not perturb offsets: each token's
// span is the byte range it actually occupies in the source.
TEST_F(AnalysisTest, whitespaceOffsetsAcrossRuns) {
  WhitespaceTokenizer tok;
  //                              0 1 23 4 5 6 7 89 0 1
  auto out = analyze(tok, tok, "  a\t\tb \n c  ");
  EXPECT_EQ((std::vector<std::string>{"a", "b", "c"}), out.terms);
  EXPECT_EQ((std::vector<int>{2, 5, 9}), out.starts);
  EXPECT_EQ((std::vector<int>{3, 6, 10}), out.ends);
}

TEST_F(AnalysisTest, keywordOffsetsSpanWholeInput) {
  KeywordTokenizer tok;
  auto out = analyze(tok, tok, "Hello World  ");
  EXPECT_EQ((std::vector<int>{0}), out.starts);
  EXPECT_EQ((std::vector<int>{13}), out.ends);  // includes trailing spaces
}

// The key contract: a rewriting filter repoints `text` at its own buffer but
// must leave the offset pointing back at the original source span.
TEST_F(AnalysisTest, offsetSurvivesRewritingFilter) {
  auto src = std::make_unique<WhitespaceTokenizer>();
  WhitespaceTokenizer& head = *src;
  LowercaseFilter filter(std::move(src));
  //                                  0123456789
  auto out = analyze(head, filter, "The QUICK");
  EXPECT_EQ((std::vector<std::string>{"the", "quick"}), out.terms);  // text rewritten
  EXPECT_EQ((std::vector<int>{0, 4}), out.starts);                   // offsets unchanged
  EXPECT_EQ((std::vector<int>{3, 9}), out.ends);
}

TEST_F(AnalysisTest, lowercaseFolds) {
  auto src = std::make_unique<WhitespaceTokenizer>();
  WhitespaceTokenizer& head = *src;
  LowercaseFilter filter(std::move(src));
  auto out = analyze(head, filter, "The QUICK bRoWn");
  EXPECT_EQ((std::vector<std::string>{"the", "quick", "brown"}), out.terms);
}

// Unicode lowercase, and only lowercase: accents and sharp-s survive (no
// casefold, no accent fold), compatibility forms are not normalized (fullwidth
// stays fullwidth) - the whitespace family touches nothing but case.
TEST_F(AnalysisTest, lowercaseUnicode) {
  auto src = std::make_unique<WhitespaceTokenizer>();
  WhitespaceTokenizer& head = *src;
  LowercaseFilter filter(std::move(src));
  auto out = analyze(head, filter, "CAFÉ Straße ＡＢＣ");
  EXPECT_EQ((std::vector<std::string>{"café", "straße", "ａｂｃ"}), out.terms);
}

// The borrow contract: a rewriting filter must not write the source bytes.
TEST_F(AnalysisTest, lowercaseDoesNotMutateSource) {
  std::string source = "Mixed CASE Words";
  std::string original = source;

  auto src = std::make_unique<WhitespaceTokenizer>();
  WhitespaceTokenizer& head = *src;
  LowercaseFilter filter(std::move(src));
  auto out = analyze(head, filter, source);

  EXPECT_EQ((std::vector<std::string>{"mixed", "case", "words"}), out.terms);
  EXPECT_EQ(original, source);  // source value left untouched
}

// Pure-lowercase tokens pass through pointing straight at the source bytes
// (zero copy); only rewritten tokens point into the filter's buffer.
TEST_F(AnalysisTest, lowercasePassThroughBorrowsSource) {
  std::string source = "abc DEF";
  auto src = std::make_unique<WhitespaceTokenizer>();
  WhitespaceTokenizer& head = *src;
  LowercaseFilter filter(std::move(src));

  head.setValue(source);
  Token& tok = head.getToken();

  ASSERT_TRUE(filter.incrementToken());
  EXPECT_EQ("abc", tok.text);
  EXPECT_EQ(source.data(), tok.text.data());  // borrows the source directly

  ASSERT_TRUE(filter.incrementToken());
  EXPECT_EQ("def", tok.text);
  EXPECT_NE(source.data() + 4, tok.text.data());  // rewritten: lives in filter buffer

  EXPECT_FALSE(filter.incrementToken());
}

// Reusing one stream across values (the multi-valued indexing pattern) works:
// setValue resets the head cursor each time.
TEST_F(AnalysisTest, reuseAcrossValues) {
  WhitespaceTokenizer tok;
  EXPECT_EQ((std::vector<std::string>{"one", "two"}), analyze(tok, tok, "one two").terms);
  EXPECT_EQ((std::vector<std::string>{"three"}), analyze(tok, tok, "three").terms);
  EXPECT_TRUE(analyze(tok, tok, "").terms.empty());
  EXPECT_EQ((std::vector<std::string>{"four", "five"}), analyze(tok, tok, "four five").terms);
}

// End-to-end through the schema-configured chain factory: the _wl chain,
// whitespace + Unicode lowercase. Stateless (no segmentation cursor),
// punctuation kept (whitespace family), accents and compatibility forms
// preserved - it touches nothing but case.
TEST_F(AnalysisTest, chainWhitespaceLowercase) {
  TextFieldType ft("body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace", {"lowercase"});
  auto chain = ft.createAnalyzer("body");
  ASSERT_NE(nullptr, chain);
  EXPECT_FALSE(chain->stateful);
  auto out = analyze(*chain, "Hello World FOO");
  EXPECT_EQ((std::vector<std::string>{"hello", "world", "foo"}), out.terms);
  out = analyze(*chain, "The QUICK Straße CAFÉ!");
  EXPECT_EQ((std::vector<std::string>{"the", "quick", "straße", "café!"}), out.terms);
}

TEST_F(AnalysisTest, chainKeyword) {
  TextFieldType ft("k", FieldType::INDEX_DOCS, "keyword");
  auto chain = ft.createAnalyzer("k");
  auto out = analyze(*chain, "Keep As Is");
  EXPECT_EQ((std::vector<std::string>{"Keep As Is"}), out.terms);
}

// The registry is the only path from a name to a stage: an unknown name (the
// old "nocopy_whitespace" alias is gone) is a teaching error naming the valid set,
// sorted (the example plugin's "example_reverse", "span2" and "describe" are registered in this binary).
TEST_F(AnalysisTest, unknownComponentIsRejected) {
  try {
    TextFieldType ft("w", FieldType::INDEX_DOCS_FREQS_POSITIONS, "nocopy_whitespace");
    FAIL() << "unknown tokenizer accepted";
  } catch (const std::invalid_argument& e) {
    // compiled-in plugins add their own components to the valid list
    std::string msg = e.what();
    EXPECT_TRUE(msg.starts_with("unknown tokenizer 'nocopy_whitespace'; valid tokenizers: ")) << msg;
    for (const char* name : {"keyword", "unicode_word", "whitespace"})
      EXPECT_NE(std::string::npos, msg.find(name)) << msg;
  }
  try {
    TextFieldType ft("w", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace", {"stemmer"});
    FAIL() << "unknown filter accepted";
  } catch (const std::invalid_argument& e) {
    std::string msg = e.what();
    EXPECT_TRUE(msg.starts_with("unknown filter 'stemmer'; valid filters: ")) << msg;
    for (const char* name : {"describe", "english_possessive", "example_reverse", "fold", "kstem", "lowercase", "nfkc_cf",
                             "span2", "stop"})
      EXPECT_NE(std::string::npos, msg.find(name)) << msg;
  }
}

TEST_F(AnalysisTest, definitionEquality) {
  auto first = Analyzer::compile({});
  auto second = Analyzer::compile({});
  api::AnalyzerDef different;
  different.tokenizer.emplace().name = "keyword";
  EXPECT_NE(first.get(), second.get());
  EXPECT_TRUE(first->sameDefinitionAs(*first));
  EXPECT_TRUE(first->sameDefinitionAs(*second));
  EXPECT_FALSE(first->sameDefinitionAs(*Analyzer::compile(different)));
}

// The compiled Analyzer owns its configuration: chains stay valid after the
// authored definition and the arena backing its views are gone.
TEST_F(AnalysisTest, analyzerOutlivesDefinition) {
  std::shared_ptr<const Analyzer> analyzer;
  {
    std::pmr::monotonic_buffer_resource arena;
    api::AnalyzerDef def;
    std::string err;
    ASSERT_TRUE(api::read_json(def, R"({"tokenizer":"unicode_word","filters":["nfkc_cf","fold"]})", arena, &err))
        << err;
    analyzer = Analyzer::compile(def);
  }
  EXPECT_TRUE(analyzer->fusedHead);
  EXPECT_TRUE(analyzer->fusedFold);
  EXPECT_EQ("unicode_word", analyzer->tokenizer->name);
  ASSERT_EQ(2u, analyzer->filters.size());
  EXPECT_EQ("fold", analyzer->filters[1]->name);
  auto chain = analyzer->createChain();
  EXPECT_EQ((std::vector<std::string>{"cafe", "strasse"}), analyze(*chain, "CAFÉ Straße").terms);
}

// ---------------------------------------------------------------------------
// Unicode conformance (uni-algo and NFKC_CF tables, Unicode 15.1.0).
//
// Gates UAX#29 word segmentation, Unicode full case folding and NFKC_CF,
// including the pinned library's independent normalization and folding data.
// The file-driven tests consume the official
// Unicode data files that cmake downloads into the build tree; they GTEST_SKIP when
// the files are absent (offline) rather than fail.
// ---------------------------------------------------------------------------
namespace {
namespace fs = std::filesystem;

// The previous implementation, retained only as an independent reference for
// non-empty scalar mappings. Its stop rule handles fold/NFKC recomposition.
std::string oldNfkcCf(std::string_view s) {
  std::string out = una::norm::to_nfkc_utf8(una::cases::to_casefold_utf8(s));
  for (;;) {
    std::string folded = una::cases::to_casefold_utf8(out);
    if (folded == out) return out;
    std::string next = una::norm::to_nfkc_utf8(folded);
    if (next == out) return out;
    out = std::move(next);
  }
}

std::string nfkc_cf(std::string_view s) {
  auto filter = makeNfkcCasefoldFilter(std::make_unique<KeywordTokenizer>());
  std::string out(s);
  filter->normalizeTerm(out);
  return out;
}

// Append code point cp to out as UTF-8.
void utf8Append(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back((char) cp);
  } else if (cp <= 0x7FF) {
    out.push_back((char) (0xC0 | (cp >> 6)));
    out.push_back((char) (0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back((char) (0xE0 | (cp >> 12)));
    out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
    out.push_back((char) (0x80 | (cp & 0x3F)));
  } else {
    out.push_back((char) (0xF0 | (cp >> 18)));
    out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
    out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
    out.push_back((char) (0x80 | (cp & 0x3F)));
  }
}

// UAX#29 word-only tokenization (letter/number-bearing segments; punctuation and
// whitespace dropped) - the shape the real tokenizer will take.
std::vector<std::string> wordTokens(std::string_view s) {
  std::vector<std::string> out;
  for (std::string_view w : una::views::word_only::utf8(s)) out.emplace_back(w);
  return out;
}
}  // namespace

// Full Unicode case folding: ASCII lowercases, sharp-s and ligatures expand.
TEST_F(AnalysisTest, uniAlgoCasefoldSanity) {
  EXPECT_EQ("strasse", una::cases::to_casefold_utf8("STRASSE"));
  EXPECT_EQ("strasse", una::cases::to_casefold_utf8("Straße"));  // sharp s -> ss
  EXPECT_EQ("ffi", una::cases::to_casefold_utf8("ﬃ"));           // U+FB03 ligature ffi
}

// NFKC_CF collapses full-width and unifies composed vs decomposed forms.
TEST_F(AnalysisTest, uniAlgoNfkcCfSanity) {
  EXPECT_EQ("abc", nfkc_cf("ＡＢＣ"));  // full-width U+FF21..FF23 -> "abc"
  // "cafe" composed (U+00E9) vs decomposed (e + U+0301) fold identically.
  // \u escapes here on purpose: the byte-level encoding difference is the test.
  EXPECT_EQ(nfkc_cf("caf\u00e9"), nfkc_cf("cafe\u0301"));
}

// UAX#29 baseline: one token per CJK ideograph; latin words stay whole;
// punctuation is dropped. ("hello 中文 world!")
TEST_F(AnalysisTest, uniAlgoWordSegmentationBaseline) {
  auto t = wordTokens("hello \xE4\xB8\xAD\xE6\x96\x87 world!");
  EXPECT_EQ((std::vector<std::string>{"hello", "\xE4\xB8\xAD", "\xE6\x96\x87", "world"}), t);
}

// The ASCII fast path the design relies on: NFKC_CF on ASCII is plain lowercase,
// so a scalar lowercase produces exactly the uni-algo result for ASCII input.
TEST_F(AnalysisTest, nfkcCfOnAsciiIsLowercase) {
  EXPECT_EQ("the quick brown fox 42", nfkc_cf("The QUICK Brown fox 42"));
}

// Full UAX#29 word-boundary conformance against the official 15.1.0 test file.
// Each line encodes break (U+00F7) / no-break (U+00D7) positions between code
// points; we compare uni-algo's segment boundaries to the expected set.
TEST_F(AnalysisTest, uax29WordBreakConformance) {
  fs::path path = testDataPath("WordBreakTest-15.1.0.txt");
  std::ifstream in(path, std::ios::binary);
  if (!in) GTEST_SKIP() << "missing " << path << " (reconfigure cmake to download)";

  int total = 0, failures = 0, firstFailLine = 0;
  std::string line;
  for (int lineNo = 1; std::getline(in, line); ++lineNo) {
    if (auto h = line.find('#'); h != std::string::npos) line.resize(h);

    std::string input;
    std::set<size_t> expected;  // break byte-offsets
    bool started = false;
    std::istringstream ts(line);
    for (std::string tok; ts >> tok;) {
      if (tok == "\xC3\xB7") {  // U+00F7 division sign: boundary here
        expected.insert(input.size());
        started = true;
      } else if (tok == "\xC3\x97") {  // U+00D7 multiplication sign: no boundary
        started = true;
      } else {
        utf8Append(input, (uint32_t) std::stoul(tok, nullptr, 16));
      }
    }
    if (!started || input.empty()) continue;

    ++total;
    std::set<size_t> actual;
    for (std::string_view seg : una::views::word::utf8(std::string_view(input)))
      actual.insert((size_t) (seg.data() - input.data()));
    actual.insert(input.size());

    if (actual != expected && failures++ == 0) firstFailLine = lineNo;
  }
  EXPECT_EQ(0, failures) << failures << " of " << total
                         << " UAX#29 word-break lines diverge; first at line " << firstFailLine;
  RecordProperty("wordbreak_lines", total);
}

// Full Unicode case-folding conformance: every common (C) and full (F) mapping
// in CaseFolding.txt must round-trip through to_casefold_utf8. (S simple / T
// Turkic rows are intentionally skipped - we fold locale-independently.)
TEST_F(AnalysisTest, caseFoldingConformance) {
  fs::path path = testDataPath("CaseFolding-15.1.0.txt");
  std::ifstream in(path, std::ios::binary);
  if (!in) GTEST_SKIP() << "missing " << path << " (reconfigure cmake to download)";

  auto trim = [](std::string s) {
    size_t b = s.find_first_not_of(" \t");
    size_t e = s.find_last_not_of(" \t");
    return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
  };

  int total = 0, failures = 0;
  uint32_t firstFailCode = 0;
  std::string line;
  while (std::getline(in, line)) {
    if (auto h = line.find('#'); h != std::string::npos) line.resize(h);
    std::vector<std::string> f;
    std::istringstream ls(line);
    for (std::string field; std::getline(ls, field, ';');) f.push_back(trim(field));
    if (f.size() < 3) continue;
    if (f[1] != "C" && f[1] != "F") continue;  // full folding = C + F rows

    std::string src;
    utf8Append(src, (uint32_t) std::stoul(f[0], nullptr, 16));
    std::string expected;
    std::istringstream ms(f[2]);
    for (std::string cp; ms >> cp;) utf8Append(expected, (uint32_t) std::stoul(cp, nullptr, 16));

    ++total;
    if (una::cases::to_casefold_utf8(src) != expected && failures++ == 0)
      firstFailCode = (uint32_t) std::stoul(f[0], nullptr, 16);
  }
  EXPECT_EQ(0, failures) << failures << " of " << total
                         << " case-folding rows diverge; first at U+" << std::hex << firstFailCode;
  RecordProperty("casefold_rows", total);
}

// Guard: the allocation counter actually observes allocations, so the zero-alloc
// assertion below cannot pass by a no-op/broken counter. The fold path returns a
// std::string and must allocate for a long non-ASCII token.
TEST_F(AnalysisTest, allocCounterObservesFoldAllocation) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counter needs jemalloc or a sanitizer";
  std::string longUni;
  for (int i = 0; i < 500; i++) longUni += "Ä";  // long, non-SSO, non-ASCII
  memtrack::AllocScope s;
  std::string folded = una::cases::to_casefold_utf8(longUni);
  long allocated = s.bytes();  // capture before any EXPECT (gtest macros allocate)
  EXPECT_GT(allocated, 0);
  EXPECT_FALSE(folded.empty());
}

// The real analysis chain: unicode_word tokenizer + nfkc_cf filter, via the
// schema factory. UAX#29 word segmentation, NFKC_CF folding, punctuation dropped.
TEST_F(AnalysisTest, chainUnicodeWordNfkcCf) {
  TextFieldType ft("body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("body");
  ASSERT_NE(nullptr, chain);
  EXPECT_TRUE(chain->stateful);  // unicode_word carries a segmentation cursor
  auto out = analyze(*chain, "The QUICK 中文 Straße café!");
  EXPECT_EQ((std::vector<std::string>{"the", "quick", "中", "文", "strasse", "café"}), out.terms);
  EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 4, 5}), out.positions);
}

// unicode_word + nfkc_cf + fold. Accents are removed so an
// accented word matches its bare form; CJK and case still handled.
TEST_F(AnalysisTest, chainUnicodeWordFold) {
  TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf", "fold"});
  auto chain = ft.createAnalyzer("t");
  auto out = analyze(*chain, "Café NAÏVE señor Straße 中文");
  EXPECT_EQ((std::vector<std::string>{"cafe", "naive", "senor", "strasse", "中", "文"}), out.terms);
}

// fold vs no-fold: the accent is dropped with fold, preserved without.
TEST_F(AnalysisTest, foldVsPreserveAccents) {
  TextFieldType folding("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf", "fold"});
  TextFieldType preserving("un", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  EXPECT_EQ((std::vector<std::string>{"cafe"}), analyze(*folding.createAnalyzer("t"), "Café").terms);
  EXPECT_EQ((std::vector<std::string>{"café"}), analyze(*preserving.createAnalyzer("un"), "Café").terms);
}

// Compatibility forms must fold even when compatibility normalization would
// expose an uppercase letter after casefolding (U+03D3 -> U+038E -> U+03CD).
TEST_F(AnalysisTest, nfkcCfFoldsCompatibilityUppercase) {
  TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto out = analyze(*ft.createAnalyzer("t"), "ϓ Ύ ύ");  // U+03D3, U+038E, U+03CD
  EXPECT_EQ((std::vector<std::string>{"ύ", "ύ", "ύ"}), out.terms);  // all fold to U+03CD
}

// Polytonic Greek retains its composed accents under table mapping plus NFC.
TEST_F(AnalysisTest, nfkcCfPolytonicGreek) {
  TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto out = analyze(*ft.createAnalyzer("t"), "\u03c4\u1fc6\u03c2 \u1f38\u03b7\u03c3\u03bf\u1fe6 \u01f0 \u03b1\u1f50\u03c4\u03cc\u03c2");  // U+1FC6, U+1F38 U+1FE6, U+01F0
  EXPECT_EQ((std::vector<std::string>{"\u03c4\u1fc6\u03c3", "\u1f30\u03b7\u03c3\u03bf\u1fe6", "\u01f0", "\u03b1\u1f50\u03c4\u03cc\u03c3"}), out.terms);  // stay precomposed
}

// Exhaustive independent gate: parse the pinned UCD rather than the generated
// header, then cross-check every non-empty mapping against the old algorithm.
TEST_F(AnalysisTest, nfkcCfUcdScalarGate) {
  fs::path path = testDataPath("DerivedNormalizationProps-15.1.0.txt");
  std::ifstream in(path, std::ios::binary);
  if (!in) GTEST_SKIP() << "missing " << path << " (reconfigure cmake to download)";
  std::vector<std::string> mapping(0x110000);
  std::vector<bool> listed(0x110000);
  for (std::string line; std::getline(in, line);) {
    line.resize(line.find('#') == std::string::npos ? line.size() : line.find('#'));
    std::istringstream fields(line);
    std::string range, prop, value;
    if (!std::getline(fields, range, ';') || !std::getline(fields, prop, ';')) continue;
    std::istringstream property(prop);
    property >> prop;
    if (prop != "NFKC_CF") continue;
    std::getline(fields, value, ';');
    std::istringstream cps(value);
    std::string mapped;
    for (std::string cp; cps >> cp;) utf8Append(mapped, (uint32_t) std::stoul(cp, nullptr, 16));
    uint32_t first = (uint32_t) std::stoul(range, nullptr, 16);
    size_t dots = range.find("..");
    uint32_t last = dots == std::string::npos ? first : (uint32_t) std::stoul(range.substr(dots + 2), nullptr, 16);
    for (uint32_t cp = first; cp <= last; ++cp) {
      listed[cp] = true;
      mapping[cp] = mapped;
    }
  }
  auto filter = makeNfkcCasefoldFilter(std::make_unique<KeywordTokenizer>());
  int identity = 0, nonempty = 0, empty = 0;
  for (uint32_t cp = 0; cp <= 0x10FFFF; ++cp) {
    if (cp >= 0xD800 && cp <= 0xDFFF) continue;
    std::string scalar;
    utf8Append(scalar, cp);
    std::string expected = listed[cp] ? mapping[cp] : scalar;
    if (!listed[cp]) ++identity;
    else if (expected.empty()) ++empty;
    else ++nonempty;
    std::string actual = scalar;
    filter->normalizeTerm(actual);
    ASSERT_EQ(una::norm::to_nfc_utf8(expected), actual) << "scalar " << cp;
    if (!expected.empty()) {
      ASSERT_EQ(oldNfkcCf(scalar), actual) << "reference scalar " << cp;
    }
  }
  EXPECT_EQ(6317, nonempty);
  EXPECT_EQ(4174, empty);
  RecordProperty("nfkc_cf_identity", identity);
}

TEST_F(AnalysisTest, nfkcCfStringsAndIdempotence) {
  std::vector<std::pair<std::string, std::string>> cases = {
      {"\u0315\u0316", "\u0316\u0315"},
      {"a\u0315\u0316", "a\u0316\u0315"},
      {"cafe\u0301", "caf\u00e9"}, {"caf\u00e9", "caf\u00e9"},
      {"co\u00adoperate", "cooperate"}, {"co\u200doperate", "cooperate"},
      {"co\u200coperate", "cooperate"}, {"co\ufe0foperate", "cooperate"},
      {"e\u200d\u0301", "\u00e9"},
      {"a\u0315\u034f\u0316", "a\u0316\u0315"},
      {"\u3164", ""}, {"\U000e0000\U000e0fff", ""},
      {"\u03b1\u1f50\u03c4\u03cc\u03c2", "\u03b1\u1f50\u03c4\u03cc\u03c3"},
      {"\u03c4\u1fc6\u03c2", "\u03c4\u1fc6\u03c3"},
  };
  std::string marks, safe;
  for (int i = 0; i < 65; ++i) {
    marks += "\u0315";  // NFC_QC=Yes: ordering alone must not bypass stream safety
    if (i && i % 30 == 0) safe += "\u034f";
    safe += "\u0315";
  }
  cases.emplace_back(marks, safe);
  EXPECT_EQ(safe, una::norm::to_nfc_utf8(marks));
  // U+0344's NFKD has two non-starters; counts must not use ccc alone.
  std::string doubleMarks;
  for (int i = 0; i < 20; ++i) doubleMarks += "\u0344";
  cases.emplace_back(doubleMarks, una::norm::to_nfc_utf8(doubleMarks));
  cases.emplace_back("\u00e1" + marks, una::norm::to_nfc_utf8("\u00e1" + marks));
  for (const auto& [input, expected] : cases) {
    std::string actual = nfkc_cf(input);
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(actual, nfkc_cf(actual));
  }
}

TEST_F(AnalysisTest, nfkcCfDropsInvisibleTokensWithoutPositionGap) {
  std::string input = "\u3164 before \u3164 \u3164 co\u00adoperate after \u3164";
  for (bool fused : {false, true}) {
    std::unique_ptr<Tokenizer> head = fused ? makeStandardTokenizer() : makeReferenceWordTokenizer();
    Tokenizer& tokenizer = *head;
    std::unique_ptr<TokenStream> tail = fused ? std::move(head) : makeNfkcCasefoldFilter(std::move(head));
    TokenChain chain(tokenizer, std::move(tail), true);
    auto out = analyze(chain, input);
    EXPECT_EQ((std::vector<std::string>{"before", "cooperate", "after"}), out.terms);
    EXPECT_EQ((std::vector<int>{0, 1, 2}), out.positions);
    EXPECT_EQ((std::vector<int>{4, 19, 31}), out.starts);
    EXPECT_EQ((std::vector<int>{10, 30, 36}), out.ends);
    out = analyze(chain, "co\u00adoperate co\u200doperate co\ufe0foperate");
    EXPECT_EQ((std::vector<std::string>{"cooperate", "cooperate", "cooperate"}), out.terms);
    EXPECT_EQ((std::vector<int>{0, 1, 2}), out.positions);
  }
}

TEST_F(AnalysisTest, nfkcCfUnicodeQuickCheckBorrowsInput) {
  auto head = std::make_unique<KeywordTokenizer>();
  Tokenizer& tokenizer = *head;
  auto filter = makeNfkcCasefoldFilter(std::move(head));
  for (std::string_view input : {"lowercase", "caf\u00e9", "\u5168\u6587", "a\u0316\u0315"}) {
    tokenizer.setValue(input);
    ASSERT_TRUE(filter->incrementToken());
    EXPECT_EQ(input.data(), tokenizer.getToken().text.data());
  }
}

TEST_F(AnalysisTest, nfkcCfIllFormedUtf8) {
  auto filter = makeNfkcCasefoldFilter(std::make_unique<KeywordTokenizer>());
  auto check = [&](const std::string& input) {
    std::string actual = input;
    filter->normalizeTerm(actual);
    if (!una::is_valid_utf8(input)) {
      EXPECT_EQ(oldNfkcCf(input), actual);
    }
    EXPECT_EQ(actual, nfkc_cf(actual));
  };
  // All one- and two-byte strings, including truncated sequences, overlongs,
  // stray continuations, valid pairs, and embedded NULs.
  for (int first = 0; first < 256; ++first) {
    check(std::string(1, (char) first));
    for (int second = 0; second < 256; ++second) check(std::string{(char) first, (char) second});
  }
  for (std::string input : {"\xe1\x80", "\xe1\x80Z", "\xf0\x90\x80", "\xed\xa0\x80",
                            "\xf4\x90\x80\x80", "\xe0\x80\x80", "\xf0\x80\x80\x80"}) check(input);
  EXPECT_EQ("\ufffdz", nfkc_cf("\xe1\x80Z"));
  EXPECT_EQ("\ufffd\ufffd\ufffd", nfkc_cf("\xed\xa0\x80"));
  for (int i = 0; i < 1000; ++i) {
    std::string bytes;
    for (int j = 0; j < 32; ++j) bytes += (char) rng.rint(256);
    // Independently repair with uni-algo's conversion API; arbitrary bytes may
    // also contain valid default-ignorables, so the old fold is no oracle here.
    std::string repaired = una::utf32to8(una::utf8to32u(bytes));
    EXPECT_EQ(nfkc_cf(repaired), nfkc_cf(bytes));
  }
}

// Class and script are the same in the composed and the fused tokenizer (the
// fused ASCII fast path stores them from its byte classes; every other word is
// classified from its code points when read).
TEST_F(AnalysisTest, wordClassAndScriptOfWords) {
  struct Case {
    const char* text;
    const char* kind;
  };
  const Case cases[] = {
      {"hello", "alpha/latin"},          {"Hello", "alpha/latin"},      {"42", "numeric/common"},
      {"3.14", "numeric/common"},        {"abc123", "alnum/latin"},     {"snake_case", "alpha/latin"},
      {"don't", "alpha/latin"},          {"café", "alpha/latin"},       {"Привет", "alpha/cyrillic"},
      {"Γειά", "alpha/greek"},           {"مرحبا", "alpha/arabic"},     {"한국어", "alpha/hangul"},
      {"カタカナ", "alpha/katakana"},    {"中", "alpha/han"},           {"の", "alpha/hiragana"},
      {"１２３", "numeric/common"},      {"ａｂｃ１", "alnum/latin"},   {"x٣", "alnum/latin"},
      {"Привет42", "alnum/cyrillic"},    {"42Привет", "alnum/cyrillic"}, {"שלום", "alpha/other"},
      {"7\u0483", "numeric/common"},  // U+0483 COMBINING CYRILLIC TITLO is a mark, not a letter
  };
  for (const auto& c : cases) {
    for (bool fused : {false, true}) {
      auto head = fused ? makeStandardTokenizer() : makeUnicodeWordTokenizer();
      Tokenizer& h = *head;
      TokenChain chain(h, fused ? std::move(head) : makeNfkcCasefoldFilter(std::move(head)), true);
      auto out = analyze(chain, c.text);
      ASSERT_EQ(1u, out.kinds.size()) << c.text << " fused=" << fused;
      EXPECT_EQ(c.kind, out.kinds[0]) << c.text << " fused=" << fused;
    }
  }
}

TEST_F(AnalysisTest, wordClassDefaultsAndReset) {
  // Tokenizers that do not classify leave the cache unknown, each pull starts
  // from the defaults, and the readers classify the input word.
  for (const char* tokenizer : {"whitespace", "keyword"}) {
    TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, tokenizer);
    auto chain = ft.createAnalyzer("t");
    Token& tok = chain->getToken();
    tok.positionLength = 7;
    tok.knownClass = WordClass::NUMERIC;
    tok.knownScript = Script::GREEK;
    chain->setValue("a1 b");
    chain->reset();
    ASSERT_TRUE(chain->tail->incrementToken());
    EXPECT_EQ(1, tok.positionLength);
    EXPECT_EQ(WordClass::UNKNOWN, tok.knownClass);
    EXPECT_EQ(Script::UNKNOWN, tok.knownScript);
    EXPECT_EQ(WordClass::ALNUM, tok.wordClass());
    EXPECT_EQ(Script::LATIN, tok.script());
  }
  // A mixed-script word reports the script of its first letter; digits first do not count.
  TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("t");
  EXPECT_EQ((std::vector<std::string>{"alnum/cyrillic"}), analyze(*chain, "7жa").kinds);
  EXPECT_EQ((std::vector<std::string>{"alpha/latin", "numeric/common", "alpha/han"}),
            analyze(*chain, "abc 123 中").kinds);
}

// The tokenizer stores the class only where its scan already knows it (the
// ASCII path); any other word is classified on the first read, and setOffset
// drops what was known.
TEST_F(AnalysisTest, wordClassIsComputedOnRead) {
  TextFieldType ft("t", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("t");
  Token& tok = chain->getToken();
  chain->setValue("Привет hello");
  chain->reset();
  ASSERT_TRUE(chain->tail->incrementToken());
  EXPECT_EQ(WordClass::UNKNOWN, tok.knownClass);
  EXPECT_EQ(Script::UNKNOWN, tok.knownScript);
  EXPECT_EQ(WordClass::ALPHA, tok.wordClass());
  EXPECT_EQ(Script::CYRILLIC, tok.knownScript);
  ASSERT_TRUE(chain->tail->incrementToken());
  EXPECT_EQ(WordClass::ALPHA, tok.knownClass);
  EXPECT_EQ(Script::LATIN, tok.knownScript);
  tok.setOffset(0, 12);  // back over "Привет"
  EXPECT_EQ(WordClass::UNKNOWN, tok.knownClass);
  EXPECT_EQ(Script::CYRILLIC, tok.script());
}

// The readers describe the input word, not the folded text: U+2163 ROMAN
// NUMERAL FOUR is a digit, while its NFKC_CF text "iv" is two Latin letters.
TEST_F(AnalysisTest, wordClassDescribesTheInputWord) {
  for (bool fused : {false, true}) {
    auto head = fused ? makeStandardTokenizer() : makeUnicodeWordTokenizer();
    Tokenizer& h = *head;
    TokenChain chain(h, fused ? std::move(head) : makeNfkcCasefoldFilter(std::move(head)), true);
    Token& tok = chain.getToken();
    chain.setValue("\u2163");
    chain.reset();
    ASSERT_TRUE(chain.tail->incrementToken());
    EXPECT_EQ("iv", tok.text);
    EXPECT_EQ("\u2163", tok.inputText());
    EXPECT_EQ(WordClass::NUMERIC, tok.wordClass());
    EXPECT_EQ(Script::COMMON, tok.script());
    EXPECT_EQ((WordClassification{WordClass::ALPHA, Script::LATIN}), classifyWord(tok.text));
  }
}

// The block shortcuts in scriptOf and classifyWord must agree with the Unicode
// tables everywhere: a code point is a letter iff it is L*, a digit iff N*.
TEST_F(AnalysisTest, scriptAndClassAgreeWithTablesForEveryCodePoint) {
  static constexpr std::pair<una::locale::script, Script> scripts[] = {
      {una::locale::script("Latn"), Script::LATIN},    {una::locale::script("Hani"), Script::HAN},
      {una::locale::script("Hira"), Script::HIRAGANA}, {una::locale::script("Kana"), Script::KATAKANA},
      {una::locale::script("Hang"), Script::HANGUL},   {una::locale::script("Thai"), Script::THAI},
      {una::locale::script("Arab"), Script::ARABIC},   {una::locale::script("Cyrl"), Script::CYRILLIC},
      {una::locale::script("Grek"), Script::GREEK},    {una::locale::script("Zyyy"), Script::COMMON},
      {una::locale::script("Zinh"), Script::COMMON}};
  auto reference = [](char32_t cp) {
    una::locale::script s = una::codepoint::get_script(cp);
    for (const auto& [tag, script] : scripts) {
      if (s == tag) return script;
    }
    return Script::OTHER;
  };
  for (char32_t cp = 0; cp <= 0x10FFFF; cp++) {
    Script script = reference(cp);
    if (scriptOf(cp) != script) {
      FAIL() << "code point U+" << std::hex << (uint32_t) cp << " is " << scriptName(scriptOf(cp)) << ", tables say "
             << scriptName(script);
    }
    if (cp >= 0xD800 && cp <= 0xDFFF) continue;  // surrogates have no UTF-8 form
    una::codepoint::prop p(cp);
    WordClassification expected = p.General_Category_L() ? WordClassification{WordClass::ALPHA, script}
                                  : p.Numeric()           ? WordClassification{WordClass::NUMERIC, Script::COMMON}
                                                          : WordClassification{WordClass::OTHER, Script::COMMON};
    WordClassification got = classifyWord(una::utf32to8(std::u32string_view(&cp, 1)));
    if (got != expected) {
      FAIL() << "code point U+" << std::hex << (uint32_t) cp << " classifies as " << wordClassName(got.wordClass) << "/"
             << scriptName(got.script) << ", tables say " << wordClassName(expected.wordClass) << "/"
             << scriptName(expected.script);
    }
  }
}

TEST_F(AnalysisTest, scriptOfCodePoints) {
  EXPECT_EQ(Script::LATIN, scriptOf('q'));
  EXPECT_EQ(Script::COMMON, scriptOf('7'));
  EXPECT_EQ(Script::COMMON, scriptOf('_'));
  EXPECT_EQ(Script::LATIN, scriptOf(0xE9));       // e acute
  EXPECT_EQ(Script::COMMON, scriptOf(0x301));     // combining acute (Inherited)
  EXPECT_EQ(Script::HAN, scriptOf(0x4E2D));
  EXPECT_EQ(Script::HIRAGANA, scriptOf(0x3042));
  EXPECT_EQ(Script::KATAKANA, scriptOf(0x30AB));
  EXPECT_EQ(Script::HANGUL, scriptOf(0xD55C));
  EXPECT_EQ(Script::THAI, scriptOf(0x0E01));
  EXPECT_EQ(Script::ARABIC, scriptOf(0x0645));
  EXPECT_EQ(Script::CYRILLIC, scriptOf(0x0416));
  EXPECT_EQ(Script::GREEK, scriptOf(0x03B1));
  EXPECT_EQ(Script::OTHER, scriptOf(0x05D0));     // Hebrew
  EXPECT_STREQ("katakana", scriptName(Script::KATAKANA));
  EXPECT_STREQ("alnum", wordClassName(WordClass::ALNUM));
}

// The fused StandardTokenizer (swapped in for unicode_word + nfkc_cf) must produce
// byte-identical tokens to the explicit two-stage chain - the optimization is
// behavior-preserving.
TEST_F(AnalysisTest, standardFusionMatchesComposedChain) {
  for (std::string_view v : {"The QUICK brown FOX 42",
                             "Café 中文 Straße señor naïve",
                             "  ...!?  mixed-CASE  ",
                             "ﬃ ligature ＡＢＣ fullwidth"}) {
    auto t1 = makeReferenceWordTokenizer();
    Tokenizer& h1 = *t1;
    auto composedTail = makeNfkcCasefoldFilter(std::move(t1));
    TokenChain composed(h1, std::move(composedTail), true);

    auto t2 = makeStandardTokenizer();
    Tokenizer& h2 = *t2;
    std::unique_ptr<TokenStream> fusedTail = std::move(t2);
    TokenChain fused(h2, std::move(fusedTail), true);

    EXPECT_EQ(analyze(composed, v).terms, analyze(fused, v).terms) << "mismatch on: " << v;
  }
}

namespace {
constexpr WordFold ALL_WORD_FOLDS[] = {WordFold::NONE, WordFold::LOWERCASE, WordFold::NFKC_CF,
                                       WordFold::NFKC_CF_ACCENTS};

// Build the composed reference chain (uni-algo unicode_word, then the fold's
// filters) and the StandardTokenizer for that fold (region dispatch + ASCII
// DFA + bulk lowercase), and return both term lists for `v`. The fast paths
// are correct iff these are always identical.
std::pair<std::vector<std::string>, std::vector<std::string>> composedVsFused(std::string_view v,
                                                                             WordFold fold) {
  auto t1 = makeReferenceWordTokenizer();
  Tokenizer& h1 = *t1;
  std::unique_ptr<TokenStream> composedTail = std::move(t1);
  if (fold == WordFold::LOWERCASE) composedTail = std::make_unique<LowercaseFilter>(std::move(composedTail));
  if (fold == WordFold::NFKC_CF || fold == WordFold::NFKC_CF_ACCENTS) {
    composedTail = makeNfkcCasefoldFilter(std::move(composedTail));
  }
  if (fold == WordFold::NFKC_CF_ACCENTS) composedTail = makeAccentFoldFilter(std::move(composedTail));
  TokenChain composed(h1, std::move(composedTail), true);

  auto t2 = makeStandardTokenizer(fold);
  Tokenizer& h2 = *t2;
  std::unique_ptr<TokenStream> fusedTail = std::move(t2);
  TokenChain fused(h2, std::move(fusedTail), true);

  Analysis a = analyze(composed, v);
  Analysis b = analyze(fused, v);
  // Positions and offsets must match too, not just the terms.
  EXPECT_EQ(a.positions, b.positions) << v;
  EXPECT_EQ(a.starts, b.starts) << v;
  EXPECT_EQ(a.ends, b.ends) << v;
  EXPECT_EQ(a.kinds, b.kinds) << v;
  return {a.terms, b.terms};
}
}  // namespace

TEST_F(AnalysisTest, unicodeWordApostrophes) {
  std::string_view input = "\u2018CAF\u00c9\u2019S\u2019 \u20191\u20182\u2018 3\u20194 O\u2018NE\u2019IL";
  for (WordFold fold : ALL_WORD_FOLDS) {
    SCOPED_TRACE((int) fold);
    auto head = makeStandardTokenizer(fold);
    Tokenizer& tokenizer = *head;
    TokenChain chain(tokenizer, std::move(head), true);
    std::string first = fold == WordFold::NONE ? "CAF\u00c9'S"
        : fold == WordFold::NFKC_CF_ACCENTS ? "cafe's" : "caf\u00e9's";
    auto out = analyze(chain, input);
    EXPECT_EQ((std::vector<std::string>{first, "1'2", "3'4", fold == WordFold::NONE ? "O'NE'IL" : "o'ne'il"}), out.terms);
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), out.positions);
    EXPECT_EQ((std::vector<int>{3, 19, 28, 34}), out.starts);
    EXPECT_EQ((std::vector<int>{12, 24, 33, 45}), out.ends);

    std::string term = "CAF\u00c9\u2018S\u2019";
    chain.normalizeTerm(term);
    EXPECT_EQ(first + "'", term);

    const char* fullwidth = fold == WordFold::NONE || fold == WordFold::LOWERCASE ? "a\uFF07b" : "a'b";
    EXPECT_EQ((std::vector<std::string>{"a\u02BCb", "a", "b", "a", "b", "a", "b", fullwidth}),
              analyze(chain, "a\u02BCb a`b a\u00B4b a\u2032b a\uFF07b").terms);
  }

  auto tokenizer = makeUnicodeWordTokenizer();
  for (std::string_view word : {"caf\u00e9", "don't"}) {
    tokenizer->setValue(word);
    tokenizer->reset();
    ASSERT_TRUE(tokenizer->incrementToken());
    EXPECT_EQ(word, tokenizer->getToken().text);
    EXPECT_EQ(word.data(), tokenizer->getToken().text.data());
  }
}

// Adversarial equivalence for the StandardTokenizer fast paths: the safe-split
// region dispatch, the ASCII word-break DFA, and the bulk ASCII lowercase must
// be invisible next to the composed chain. Curly apostrophes/quotes and accents
// exercise mixed ASCII/non-ASCII region routing; mids and underscores the DFA
// join rules; format/combining/emoji codepoints the region boundary logic.
TEST_F(AnalysisTest, standardFusionAdversarialEquivalence) {
  const char* cases[] = {
      "\u2018don\u2019t\u2019 \u2019can\u2018t\u2018 1\u20182 3\u20194",
      "“Quoted” and—dashed",                // curly quotes, em dash
      "Pávlovna said don't go before 3.14 or 1,000",
      "a:b 1:2 a,b b;c 1;2 a.b.c x..y can't. 'tis 'quoted'",
      "_ __ _x x_ a_1 x_:y 1_.2 _'_",
      "tab\tsep\r\nlines\vvtab\fformfeed  double  space",
      "x\u00ady soft\u00adhyphen",             // U+00AD soft hyphen: Format, glued by WB4
      "combining a\u0301 mark \u0301orphan-after-space",  // U+0301 combining acute
      "nb\u00a0sp word\u00a0joined",            // NBSP suppresses the safe split
      "ＡＢＣ １２ fullwidth",         // NFKC maps to ASCII
      "ﬃ ligature ﬁnal",
      "中文mixed汉字words",                // CJK adjacent to ASCII
      "Большой ТЕАТР",
      "ΣΟΦΟΣ ὈΔΥΣΣΕΎΣ",
      "\U0001f1fa\U0001f1f8\U0001f1eb\U0001f1f7 flags \U0001f44d\U0001f3fb emoji",
      " \t leading and trailing \r\n ",
      "...  !!!  ---  ()[]{}",
      "ALLCAPS MixedCase lowercase 0123456789",
      "",
  };
  for (std::string_view v : cases) {
    for (WordFold fold : ALL_WORD_FOLDS) {
      auto [composed, fused] = composedVsFused(v, fold);
      EXPECT_EQ(composed, fused) << "fold=" << (int) fold << " mismatch on: " << v;
    }
  }
}

// Every WordBreakTest input sequence through both chains. The corpus is dense
// in exotic boundary machinery (ZWJ, regional indicators, Extend/Format runs,
// CR LF, WSegSpace) and stress-tests the safe-split region scanner against
// codepoints it must route to the conformant path.
TEST_F(AnalysisTest, standardFusionMatchesComposedOnWordBreakCorpus) {
  fs::path path = testDataPath("WordBreakTest-15.1.0.txt");
  std::ifstream in(path, std::ios::binary);
  if (!in) GTEST_SKIP() << "missing " << path << " (reconfigure cmake to download)";

  int total = 0;
  for (std::string l; std::getline(in, l);) {
    if (auto h = l.find('#'); h != std::string::npos) l.resize(h);
    std::string input;
    std::istringstream ts(l);
    for (std::string tok; ts >> tok;) {
      if (tok != "\xC3\xB7" && tok != "\xC3\x97")  // skip break/no-break marks
        utf8Append(input, (uint32_t) std::stoul(tok, nullptr, 16));
    }
    if (input.empty()) continue;
    ++total;
    for (WordFold fold : ALL_WORD_FOLDS) {
      auto [composed, fused] = composedVsFused(input, fold);
      ASSERT_EQ(composed, fused) << "fold=" << (int) fold << " WordBreakTest input: " << l;
    }
  }
  RecordProperty("wordbreak_equivalence_lines", total);
}

// Randomized equivalence: values assembled from atoms chosen to stress the
// region splitter (every ASCII whitespace byte, mids, curly punctuation,
// accents, CJK, combining marks, format chars, emoji/RI, fullwidth forms).
TEST_F(AnalysisTest, standardFusionRandomizedEquivalence) {
  const char* atoms[] = {
      "the", "Quick", "BROWN", "fox42", "3.14", "1,000", "a:b", "1:2", "x_y", "_",
      "can't", "x..y", ".", ",", ":", ";", "'", "\"", "-", "(", ")",
      " ", "  ", "\t", "\n", "\r\n", "\v", "\f",
      "don’t", "“", "”", "—", "café", "Pávlovna",
      "straße", "中文", "\u0301", "\u00ad", "\u200d", "\u00a0",
      "ＡＢ", "\U0001f1fa\U0001f1f8", "\U0001f44d",
  };
  int natoms = (int) (sizeof(atoms) / sizeof(atoms[0]));
  for (int round = 0; round < 300; round++) {
    std::string v;
    int n = (int) rng.rint(40);
    for (int i = 0; i < n; i++) v += atoms[rng.rint(natoms)];
    for (WordFold fold : ALL_WORD_FOLDS) {
      auto [composed, fused] = composedVsFused(v, fold);
      ASSERT_EQ(composed, fused) << "fold=" << (int) fold << " value: " << v;
    }
  }
}

// Synthetic scientific article text (the production shape: long, mostly
// ASCII values with sparse non-ASCII) through both chains. Long values make the
// fused tokenizer hand big multi-word ASCII spans to the DFA between
// non-ASCII regions.
TEST_F(AnalysisTest, standardFusionMatchesComposedOnScientificText) {
  for (uint64_t seed = 1; seed <= 6; seed++) {
    std::string v = scientificText(8 * 1024, seed);
    for (WordFold fold : ALL_WORD_FOLDS) {
      auto [composed, fused] = composedVsFused(v, fold);
      ASSERT_EQ(composed, fused) << "fold=" << (int) fold << " seed " << seed;
    }
  }
}

// One non-ASCII character planted at every offset of a long ASCII value full
// of whitespace kinds and mid chars, so the region split before it lands at
// every distance from the SIMD scan's block boundaries and from whitespace.
TEST_F(AnalysisTest, standardFusionNonAsciiAtEveryOffset) {
  std::string ascii;
  while (ascii.size() < 100) ascii += "Ab c\td.e 1,2\n x:y  _z o'k\r\nFoO ";
  for (std::string_view planted : {"\u00e9", "\u00a0", "\u0301", "\u2019", "\u00df", "\u0130",
                                   "\uFB01", "\uFF21", "\u200d", "\xff"}) {
    for (size_t pos = 0; pos <= ascii.size(); pos++) {
      std::string v = ascii.substr(0, pos);
      v += planted;
      v += ascii.substr(pos);
      for (WordFold fold : ALL_WORD_FOLDS) {
        auto [composed, fused] = composedVsFused(v, fold);
        ASSERT_EQ(composed, fused) << "fold=" << (int) fold << " pos " << pos << " value: " << v;
      }
    }
  }
}

// Pin the ASCII fast-path word-break semantics directly (all pure-ASCII, so
// these stay on the byte-class DFA): '.'/'\'' join same-kind pairs, ':' joins
// letters only, ',' joins digits only, '_' joins but is not a word by itself,
// and a trailing mid char never joins.
TEST_F(AnalysisTest, standardAsciiWordBreakSemantics) {
  TextFieldType ft("wl", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("wl");
  EXPECT_EQ((std::vector<std::string>{"can't", "stop", "won't", "3.14", "1,000", "a:b", "1", "2",
                                      "a", "b", "_tag", "x_1", "a.b.c", "x", "y"}),
            analyze(*chain, "Can't STOP won't 3.14 1,000 a:b 1:2 a,b _tag x_1 a.b.c x..y").terms);
  EXPECT_EQ((std::vector<std::string>{"x"}), analyze(*chain, "_ x").terms);
  EXPECT_EQ((std::vector<std::string>{"end"}), analyze(*chain, "end.").terms);
}

// Offsets through the fused StandardTokenizer, both the ASCII DFA fast path and
// the uni-algo path. They are byte spans into the original value, surviving the
// lowercasing/NFKC_CF rewrite of `text`.
TEST_F(AnalysisTest, standardOffsets) {
  TextFieldType ft("wl", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("wl");

  //                                  0123456789012345678
  auto ascii = analyze(*chain, "The Quick BROWN fox");
  EXPECT_EQ((std::vector<std::string>{"the", "quick", "brown", "fox"}), ascii.terms);
  EXPECT_EQ((std::vector<int>{0, 4, 10, 16}), ascii.starts);
  EXPECT_EQ((std::vector<int>{3, 9, 15, 19}), ascii.ends);

  // Non-ASCII region routed to uni-algo. "café" is 5 bytes (é is 2); the offset
  // is the source span even though NFKC_CF repoints text at its scratch buffer.
  auto wide = analyze(*chain, "café World");
  EXPECT_EQ((std::vector<std::string>{"café", "world"}), wide.terms);
  EXPECT_EQ((std::vector<int>{0, 6}), wide.starts);
  EXPECT_EQ((std::vector<int>{5, 11}), wide.ends);
}

// Offsets through the standalone unicode_word tokenizer (no nfkc fusion). Each
// CJK ideograph is its own 3-byte segment.
TEST_F(AnalysisTest, unicodeWordOffsets) {
  TextFieldType ft("w", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word");
  auto chain = ft.createAnalyzer("w");
  auto out = analyze(*chain, "Hello 中文 World");
  EXPECT_EQ((std::vector<std::string>{"Hello", "中", "文", "World"}), out.terms);
  EXPECT_EQ((std::vector<int>{0, 6, 9, 13}), out.starts);
  EXPECT_EQ((std::vector<int>{5, 9, 12, 18}), out.ends);
}

// The ASCII path must be allocation-free per value once buffers are warm: the
// bulk lowercase reuses `lowered`, DFA tokens are views into it, and no
// uni-algo view or NFKC scratch is touched for pure-ASCII regions.
TEST_F(AnalysisTest, standardAsciiPathAllocationFree) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counter needs jemalloc or a sanitizer";
  auto t = makeStandardTokenizer();
  Tokenizer& head = *t;
  std::unique_ptr<TokenStream> tail = std::move(t);
  std::string_view v = "The Quick brown FOX jumps over 42 lazy dogs don't stop a:b 3.14";
  size_t bytes = 0;
  auto run = [&] {
    head.setValue(v);
    tail->reset();
    while (tail->incrementToken()) bytes += head.getToken().text.size();
  };
  run();  // warm the lowered-value buffer
  memtrack::AllocScope s;
  run();
  long allocated = s.bytes();  // capture before any EXPECT (gtest macros allocate)
  EXPECT_EQ(0, allocated);
  EXPECT_GT(bytes, 0u);
}

// unicode_word + lowercase compiles to one fused stage. Terms match the
// composed chain (see composedVsFused), and the bare-term normalization used
// for multiterm literals still lowercases.
TEST_F(AnalysisTest, unicodeWordLowercaseFuses) {
  std::pmr::monotonic_buffer_resource arena;
  api::AnalyzerDef def;
  ASSERT_TRUE(api::read_json(def, R"({"tokenizer":"unicode_word","filters":["lowercase","kstem"]})", arena));
  auto analyzer = Analyzer::compile(def);
  EXPECT_TRUE(analyzer->fusedLowercase);
  EXPECT_FALSE(analyzer->fusedHead);
  auto chain = analyzer->createChain();
  EXPECT_EQ((std::vector<std::string>{"the", "café", "école", "pony"}),
            analyze(*chain, "The CAFÉ École PONIES").terms);
  std::string term = "ÉCOLE Ponies";
  chain->normalizeTerm(term);
  EXPECT_EQ("école ponies", term);
}

// unicode_word without a fold filter preserves case and accents.
TEST_F(AnalysisTest, chainUnicodeWordNoFilter) {
  TextFieldType ft("w", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word");
  auto chain = ft.createAnalyzer("w");
  auto out = analyze(*chain, "Hello 中文 World");
  EXPECT_EQ((std::vector<std::string>{"Hello", "中", "文", "World"}), out.terms);
}

// Reusing one stateful chain across values: reset() rebuilds the segmentation
// cursor each time, including empty/punctuation-only values.
TEST_F(AnalysisTest, unicodeWordReuseAcrossValues) {
  TextFieldType ft("b", FieldType::INDEX_DOCS_FREQS_POSITIONS, "unicode_word", {"nfkc_cf"});
  auto chain = ft.createAnalyzer("b");
  EXPECT_EQ((std::vector<std::string>{"one", "two"}), analyze(*chain, "One TWO").terms);
  EXPECT_EQ((std::vector<std::string>{"中", "文"}), analyze(*chain, "中文").terms);
  EXPECT_TRUE(analyze(*chain, "  ...  ").terms.empty());
  EXPECT_EQ((std::vector<std::string>{"café"}), analyze(*chain, "CAFÉ").terms);
}

// UAX#29 word segmentation yields string_views into the source, so iterating it
// must not allocate - the hot-path property the real tokenizer relies on. Checked
// for both ASCII and multibyte input.
TEST_F(AnalysisTest, wordSegmentationIsAllocationFree) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counter needs jemalloc or a sanitizer";
  // Returns {heap bytes allocated, total segment bytes}; the byte count keeps the
  // loop observable and lets us assert it actually produced segments.
  auto segAllocs = [](std::string_view in) {
    size_t bytes = 0;
    memtrack::AllocScope s;
    for (std::string_view w : una::views::word_only::utf8(in)) bytes += w.size();
    long allocated = s.bytes();
    return std::pair<long, size_t>(allocated, bytes);
  };
  std::string ascii = "the quick brown fox jumps over the lazy dog";
  std::string uni = "café 中文 naïve Ärger test";

  segAllocs(ascii);  // warm up (settle any one-time init)
  segAllocs(uni);
  auto [asciiAllocs, asciiBytes] = segAllocs(ascii);
  auto [uniAllocs, uniBytes] = segAllocs(uni);
  EXPECT_EQ(0, asciiAllocs);
  EXPECT_EQ(0, uniAllocs);
  EXPECT_GT(asciiBytes, 0u);  // the loops really produced segments
  EXPECT_GT(uniBytes, 0u);
}

namespace {

std::unique_ptr<TokenChain> chainOf(std::string_view json) {
  std::pmr::monotonic_buffer_resource arena;
  api::AnalyzerDef def;
  std::string err;
  if (!api::read_json(def, json, arena, &err)) throw std::runtime_error(err);
  return Analyzer::compile(def)->createChain();
}

}  // namespace

TEST_F(AnalysisTest, builtinPresetsAnalyze) {
  auto english = chainOf(R"({"name":"english"})");
  EXPECT_EQ((std::vector<std::string>{"winter", "tale", "pony"}), analyze(*english, "Winter's TALE Ponies").terms);
  auto standard = chainOf(R"("standard")");
  EXPECT_EQ((std::vector<std::string>{"winter's", "tale", "ponies"}), analyze(*standard, "Winter's TALE Ponies").terms);
}

// The example plugin's strip_x char filter runs before the tokenizer, maps
// offsets back to the source and takes part in multiterm normalization.
TEST_F(AnalysisTest, pluginCharFilterOffsetsAndNormalization) {
  auto chain = chainOf(R"({"name":"example"})");  // char filter strip_x, then lowercase + reverse
  auto out = analyze(*chain, "Hxello wxorld");
  EXPECT_EQ((std::vector<std::string>{"olleh", "dlrow"}), out.terms);
  EXPECT_EQ((std::vector<int>{0, 7}), (std::vector<int>{chain->sourceOffset(out.starts[0], false),
                                                         chain->sourceOffset(out.starts[1], false)}));
  EXPECT_EQ((std::vector<int>{6, 13}), (std::vector<int>{chain->sourceOffset(out.ends[0], true),
                                                          chain->sourceOffset(out.ends[1], true)}));
  EXPECT_EQ((std::vector<std::string>{"ba"}), analyze(*chain, "xx ab").terms);
  EXPECT_TRUE(analyze(*chain, "xxx").terms.empty());
  std::string term = "HxELLO";
  chain->normalizeTerm(term);  // strip_x (normalizing), then lowercase, then reverse
  EXPECT_EQ("olleh", term);
}
