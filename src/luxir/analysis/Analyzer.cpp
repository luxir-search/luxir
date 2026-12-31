// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/analysis/Analyzer.h"
#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/analysis/AsciiScan.h"
#include "luxir/analysis/KStemmer.h"
#include "luxir/analysis/NfkcCfData.h"
#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/util/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <boost/unordered/unordered_flat_set.hpp>
#include <functional>
#include <initializer_list>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "luxir/api/luxir_types.hpp"
#include <glaze/glaze.hpp>

#include <uni_algo/case.h>
#include <uni_algo/norm.h>
#include <uni_algo/ranges_word.h>
#include <uni_algo/prop.h>
#include <uni_algo/ranges_conv.h>
#include <uni_algo/script.h>
#include <uni_algo/version.h>

// The uni-algo dependency is confined to this translation unit; the rest of the
// codebase sees only the factory functions declared in Analyzer.h. uni-algo is
// pinned/vendored. Its Unicode data version contributes to analysis fingerprints.

namespace luxir {

namespace {

// The script of a code point in the common blocks that hold only letters (no
// digits, no marks, no punctuation), without the property tables; UNKNOWN
// anywhere else. AnalysisTest checks it against the tables for every code point.
Script letterScript(char32_t cp) {
  if (cp >= 0x4E00 && cp <= 0x9FFF) return Script::HAN;
  if (cp >= 0xAC00 && cp <= 0xD7A3) return Script::HANGUL;
  if (cp >= 0x3041 && cp <= 0x3096) return Script::HIRAGANA;
  if (cp >= 0x30A1 && cp <= 0x30FA) return Script::KATAKANA;
  if (cp >= 0x0410 && cp <= 0x044F) return Script::CYRILLIC;
  if ((cp >= 0x3B1 && cp <= 0x3C9) || (cp >= 0x391 && cp <= 0x3A9 && cp != 0x3A2)) return Script::GREEK;
  if (cp >= 0xC0 && cp <= 0x24F && cp != 0xD7 && cp != 0xF7) return Script::LATIN;
  return Script::UNKNOWN;
}

}  // namespace

Script scriptOf(char32_t cp) {
  if (cp < 0x80) return ((cp | 0x20) >= 'a' && (cp | 0x20) <= 'z') ? Script::LATIN : Script::COMMON;
  if (Script s = letterScript(cp); s != Script::UNKNOWN) return s;
  static constexpr una::locale::script latin("Latn"), han("Hani"), hiragana("Hira"), katakana("Kana"),
      hangul("Hang"), thai("Thai"), arabic("Arab"), cyrillic("Cyrl"), greek("Grek"), common("Zyyy"),
      inherited("Zinh");
  una::locale::script s = una::codepoint::get_script(cp);
  if (s == latin) return Script::LATIN;
  if (s == common || s == inherited) return Script::COMMON;
  if (s == han) return Script::HAN;
  if (s == hiragana) return Script::HIRAGANA;
  if (s == katakana) return Script::KATAKANA;
  if (s == hangul) return Script::HANGUL;
  if (s == thai) return Script::THAI;
  if (s == arabic) return Script::ARABIC;
  if (s == cyrillic) return Script::CYRILLIC;
  if (s == greek) return Script::GREEK;
  return Script::OTHER;
}

const char* scriptName(Script script) {
  static constexpr const char* names[] = {"unknown", "common", "latin", "han", "hiragana", "katakana",
                                          "hangul", "thai", "arabic", "cyrillic", "greek", "other"};
  return names[(size_t) script];
}

const char* wordClassName(WordClass wordClass) {
  static constexpr const char* names[] = {"unknown", "alpha", "numeric", "alnum", "other"};
  return names[(size_t) wordClass];
}

WordClassification classifyWord(std::string_view word) {
  bool alpha = false, numeric = false;
  Script script = Script::COMMON;
  auto letter = [&](Script s) {
    alpha = true;
    if (script == Script::COMMON) script = s;  // the first letter that has a script
  };
  // Most words are ASCII or start with an ASCII run; only decode from the first high byte.
  size_t ascii = 0;
  for (; ascii < word.size() && (unsigned char) word[ascii] < 0x80; ascii++) {
    unsigned char c = (unsigned char) word[ascii];
    if (c >= '0' && c <= '9') {
      numeric = true;
    } else if ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') {
      letter(Script::LATIN);
    }
  }
  if (ascii < word.size()) {
    for (char32_t cp : una::views::utf8(word.substr(ascii))) {
      if (Script s = letterScript(cp); s != Script::UNKNOWN) {
        letter(s);
        continue;
      }
      una::codepoint::prop p(cp);
      if (p.General_Category_L()) {
        letter(scriptOf(cp));
      } else if (p.Numeric()) {
        numeric = true;
      }
      // anything else (marks, symbols, '_') is neither, whatever its script
    }
  }
  WordClass wordClass = alpha ? (numeric ? WordClass::ALNUM : WordClass::ALPHA)
                              : (numeric ? WordClass::NUMERIC : WordClass::OTHER);
  return {wordClass, script};
}

void Token::classify() {
  WordClassification c = classifyWord(inputText());
  knownClass = c.wordClass;
  knownScript = c.script;
}

namespace {

static_assert(UNI_ALGO_UNICODE_VERSION == nfkc_cf_data::unicodeVersion,
              "Regenerate NFKC_CF tables when upgrading uni-algo's Unicode data");

// Apply after word breaking: U+2018 and U+2019 are MidNumLet, so a word span
// contains them only where they join letters or digits under UAX#29.
std::string_view normalizeWordApostrophes(std::string_view word, std::string& buf) {
  size_t copied = 0;
  for (size_t i = word.find('\xe2'); i != word.npos && word.size() - i >= 3; i = word.find('\xe2', i + 1)) {
    auto mark = word.substr(i, 3);
    if (mark != "\u2018" && mark != "\u2019") continue;
    if (copied == 0) buf.clear();
    buf.append(word.substr(copied, i - copied));
    buf.push_back('\'');
    copied = i + 3;
  }
  if (copied == 0) return word;
  buf.append(word.substr(copied));
  return buf;
}

void normalizeWordApostrophes(std::string& term) {
  std::string buf;
  if (normalizeWordApostrophes(term, buf).data() != term.data()) term = std::move(buf);
}

// UAX#29 word-boundary tokenizer straight over uni-algo, codepoint by
// codepoint. Emits word-like segments only (letters, numbers, ideographs, ...);
// punctuation and whitespace runs are dropped, like Lucene's StandardTokenizer.
// Tokens borrow the source unless an apostrophe is rewritten. Chains use the
// region-dispatching StandardTokenizer below; this is the conformance oracle
// its fast paths are tested against.
class ReferenceWordTokenizer : public Tokenizer {
  using View = decltype(una::views::word_only::utf8(std::declval<std::string_view>()));
  using Iter = decltype(std::declval<View&>().begin());
  std::optional<View> view;  // word_only view over the current value
  Iter it{};                 // cursor into `view`
  std::string apostropheBuf;

public:
  // setValue (run by the chain before reset) has populated start_/end_.
  void reset() override {
    view.emplace(una::views::word_only::utf8(std::string_view(start_, (size_t) (end_ - start_))));
    it = view->begin();
  }

  bool incrementToken() override {
    token.clear();
    if (!view || it == view->end()) return false;
    std::string_view w = *it;  // word_only yields a view into the source value
    token.text = normalizeWordApostrophes(w, apostropheBuf);
    token.setOffset((int) (w.data() - base_), (int) (w.data() + w.size() - base_));
    ++it;
    return true;
  }

  void normalizeTerm(std::string& term) override { normalizeWordApostrophes(term); }
};

// Conservative NFC + stream-safe quick check. Counts use NFKD, as required
// by the Stream-Safe Text Process (and by uni-algo), rather than just ccc != 0.
struct NfcQuickCheck {
  unsigned lastCcc = 0;
  unsigned nonstarters = 0;
  bool yes = true;

  void add(const nfkc_cf_data::Record& record) {
    unsigned props = record.props;
    unsigned ccc = props & 255;
    unsigned lead = (props >> 9) & 3;
    nonstarters = lead ? nonstarters + lead : (props >> 11);
    if ((props & 256) || (ccc && ccc < lastCcc) || nonstarters > 30) yes = false;
    lastCcc = ccc;
  }
};

bool isNfcQuickYes(std::string_view in) {
  NfcQuickCheck check;
  for (char32_t cp : una::views::utf8(in)) {
    check.add(nfkc_cf_data::lookup((uint32_t) cp));
    if (!check.yes) return false;
  }
  return true;
}

// Unicode 15.1.0 toNFKC_Casefold: map each scalar through NFKC_CF (including
// default-ignorable removal), then NFC. No iteration. uni-algo's NFC is
// stream-safe: it inserts CGJ U+034F when NFKD would exceed 30 non-starters.
// Such adversarial runs are deterministic and idempotent, but can differ from
// ICU's bytes. Decoding uses uni-algo's bounded UTF-8 view, with U+FFFD per
// maximal subpart on ill-formed input, just like its normalization routines.
// Returns `in` itself when unchanged and NFC quick-check Yes in canonical order
// and stream-safe. Keep the common ASCII tiers independent of Unicode tables.
std::string_view applyNfkcCf(std::string_view in, std::string& buf) {
  bool hasUpper = false, hasNonAscii = false;
  for (unsigned char c : in) {
    if (c & 0x80) { hasNonAscii = true; break; }
    if (c >= 'A' && c <= 'Z') hasUpper = true;
  }
  if (hasNonAscii) {
    NfcQuickCheck check;
    bool rewritten = false;
    auto decoded = una::views::utf8(in);
    for (auto it = decoded.begin(); it != decoded.end(); ++it) {
      uint32_t cp = (uint32_t) *it;
      const auto& record = nfkc_cf_data::lookup(cp);
      if (!rewritten && check.yes) check.add(record);
      std::string_view bytes(it.begin(), (size_t) (it.end() - it.begin()));
      bool invalid = cp == 0xFFFD && bytes != "\xef\xbf\xbd";
      if (record.mapping || invalid) {
        if (!rewritten) {
          buf.assign(in.data(), (size_t) (it.begin() - in.begin()));
          rewritten = true;
        }
        if (invalid) buf.append("\xef\xbf\xbd");
        else buf.append((const char*) nfkc_cf_data::utf8 + (record.mapping & 0xFFFFFF),
                        (record.mapping >> 24) & 127);
      } else if (rewritten) {
        buf.append(bytes);
      }
    }
    if (rewritten) {
      if (!isNfcQuickYes(buf)) buf = una::norm::to_nfc_utf8(buf);
      return buf;
    }
    if (check.yes) return in;
    buf = una::norm::to_nfc_utf8(in);
    return buf;
  }
  if (hasUpper) {
    buf.assign(in);
    for (char& c : buf) {
      if (c >= 'A' && c <= 'Z') c = (char) (c + ('a' - 'A'));
    }
    return buf;
  }
  return in;  // pure lowercase ASCII
}

// --- ASCII fast path for the fused standard tokenizer -----------------------
//
// uni-algo's UAX#29 walk is the dominant cost of the standard chain (~3/4 of
// tokenization time on a book corpus), and it runs codepoint-by-codepoint
// regardless of how ASCII the input is. The fast path
// below reproduces UAX#29 word breaking *exactly* on ASCII with a byte-class
// table, so pure-ASCII stretches never touch the library. Equivalence with the
// composed unicode_word + nfkc_cf chain is asserted in AnalysisTest (targeted
// cases, the WordBreakTest corpus, and a randomized mixed corpus).
//
// Byte classes (from WordBreakProperty.txt, ASCII range):
//   word chars: letters (ALetter), digits (Numeric), '_' (ExtendNumLet).
//     Adjacent word chars always join (WB5, WB8, WB9, WB10, WB13a, WB13b).
//   mid chars: join a kind-matched word char on each side (one lookahead):
//     ':' (MidLetter) letter-letter only (WB6/7); ',' ';' (MidNum) digit-digit
//     only (WB11/12); '.' '\'' (MidNumLet / Single_Quote) either same-kind
//     pair. Runs of mid chars never join ("x..y" breaks).
//   everything else breaks. (TAB is WB class Other, not whitespace, but Other
//   breaks on both sides exactly like whitespace, so word output is the same.)
// A run with no letter or digit (a bare "_") is not a word: word_only filters
// segments by their max word-break property and ExtendNumLet < Numeric.
enum AsciiWb : unsigned char {
  // Bit flags, so a word's kinds are the OR of its bytes' classes.
  WB_BRK = 0, WB_LET = 1, WB_NUM = 2, WB_ENL = 4, WB_MID_LET = 8, WB_MID_NUM = 16, WB_MID_BOTH = 32
};

struct AsciiWbTable {
  unsigned char cls[256];
  constexpr AsciiWbTable() : cls() {
    for (int c = 'a'; c <= 'z'; c++) cls[c] = WB_LET;
    for (int c = 'A'; c <= 'Z'; c++) cls[c] = WB_LET;
    for (int c = '0'; c <= '9'; c++) cls[c] = WB_NUM;
    cls[(unsigned char) '_'] = WB_ENL;
    cls[(unsigned char) ':'] = WB_MID_LET;
    cls[(unsigned char) ','] = WB_MID_NUM;
    cls[(unsigned char) ';'] = WB_MID_NUM;
    cls[(unsigned char) '.'] = WB_MID_BOTH;
    cls[(unsigned char) '\''] = WB_MID_BOTH;
    // high bytes stay WB_BRK; they never reach the DFA (a region containing
    // one is routed to uni-algo instead)
  }
};
constexpr AsciiWbTable wbTable;

static_assert(offsetof(Token, knownScript) == offsetof(Token, knownClass) + 1);
constexpr uint16_t asciiClass(WordClass wordClass, Script script) {
  return (uint16_t) ((unsigned) wordClass | ((unsigned) script << 8));
}

inline bool isWbWord(unsigned char cls) { return (unsigned) (cls - 1) < 4u; }  // LET, NUM or ENL

inline bool isAscii(std::string_view s) {
  return ascii::findNonAscii(s.data(), s.size()) == s.size();
}

inline bool isAsciiWs(unsigned char c) {
  return c == ' ' || (c >= '\t' && c <= '\r');  // \t \n \v \f \r
}

// The unicode_word tokenizer: UAX#29 word segmentation, optionally with the
// chain's leading case filter applied in the same stage. WordFold::NONE is
// plain unicode_word; LOWERCASE fuses unicode_word + lowercase; NFKC_CF fuses
// unicode_word + nfkc_cf, and NFKC_CF_ACCENTS also a following `fold` (the _t
// chain), only as an equivalent shortcut: fold stays a separate, optional
// component (lossy, language-dependent; it is what distinguishes _t from _un).
// Each fused mode is equivalent to the composed chain (asserted in
// AnalysisTest) without the extra filter hop / redundant ASCII scan.
//
// Hot-path structure: with a case filter, reset() copies the value into
// `lowered`, ASCII-lowercasing in one bulk SIMD pass (ASCII byte ops cannot
// corrupt multibyte UTF-8 sequences, and pre-lowercasing ASCII changes neither
// word-break classes nor NFKC_CF or lowercase output, which subsume it).
// Without one, the scan runs over the value itself. The scan then carves the value into regions delimited
// at *safe splits*: an ASCII whitespace byte followed by an ASCII byte (or end).
// ASCII whitespace always hard-breaks words (WSegSpace/CR/LF/Newline classes;
// TAB is Other, which also breaks both sides), and the only UAX#29 rule that
// reaches across a character is WB4 gluing Extend/Format/ZWJ onto it - all
// non-ASCII, ruled out by the followed-by-ASCII condition. So each region
// segments independently and boundaries match whole-value segmentation.
// Regions are found from the non-ASCII bytes, not the whitespace: a SIMD scan
// locates the next high byte, everything up to the last safe split before it
// is one pure-ASCII region (usually many words) for the byte-class DFA above,
// with no per-token fold work at all (already lowercased, NFKC is a no-op on
// ASCII), and the region holding the high byte, up to the next safe split
// after it, goes through uni-algo word_only, apostrophe normalization and any
// fused filters.
//
// Tokens point into the value or `lowered` (or the apostrophe / case / fold scratch
// buffers): the producer's private reusable buffers, per the borrow contract.
class StandardTokenizer : public Tokenizer {
  using View = decltype(una::views::word_only::utf8(std::declval<std::string_view>()));
  using Iter = decltype(std::declval<View&>().begin());
  std::string lowered;           // ASCII-lowercased copy of the value, with a case filter
  const char* textBase = nullptr;  // the scanned text: the value or lowered.data()
  const char* cur = nullptr;     // region scan cursor into the scanned text
  const char* valEnd = nullptr;
  const char* nextHigh = nullptr;  // first non-ASCII byte at or after cur once refreshed; valEnd if none
  const char* dfaCur = nullptr;  // active pure-ASCII region: [dfaCur, dfaEnd)
  const char* dfaEnd = nullptr;
  std::optional<View> view;      // active non-ASCII region: word_only over it
  Iter it{};
  std::string apostropheBuf;      // apostrophe normalization scratch for the current token
  std::string buf;               // case-filter scratch for the current token
  std::string foldBuf;           // accent-fold scratch for the current token
  const WordFold fold;

public:
  explicit StandardTokenizer(WordFold fold) : fold(fold) {}

  void reset() override {
    size_t n = (size_t) (end_ - start_);
    if (fold == WordFold::NONE) {
      textBase = start_;
    } else {
      const char* src = start_;
      lowered.resize_and_overwrite(n, [src](char* dst, size_t len) {
        ascii::lowerCopy(dst, src, len);
        return len;
      });
      textBase = lowered.data();
    }
    cur = textBase;
    valEnd = cur + n;
    nextHigh = cur + ascii::findNonAscii(cur, n);
    dfaCur = dfaEnd = nullptr;
    view.reset();
  }

  // A bare term also gets the character rewrite and any fused filters. A
  // prefix can end in an apostrophe that is internal to the full word.
  void normalizeTerm(std::string& term) override {
    normalizeWordApostrophes(term);
    if (fold == WordFold::NONE) return;
    std::string scratch;
    std::string_view folded = fold == WordFold::LOWERCASE ? applyLowercase(term, scratch)
                                                          : applyNfkcCf(term, scratch);
    if (folded.data() != term.data()) term.assign(folded);
    if (fold == WordFold::NFKC_CF_ACCENTS && !isAscii(term)) term = una::norm::to_unaccent_utf8(term);
  }

  // Aligned because the inlined ASCII DFA loop below is sensitive to where the
  // linker puts it: an unlucky offset cost ~10% on the ASCII benchmarks.
  [[gnu::aligned(64)]] bool incrementToken() override {
    token.clear();
    for (;;) {
      // Drain the active region first. The ASCII DFA is the hot path and stays
      // inline; the uni-algo drain and the region dispatch are out of line.
      if (dfaCur != dfaEnd) {
        if (asciiNext()) return true;
      } else if (view) {
        if (viewNext()) return true;
      } else if (!nextRegion()) {
        return false;
      }
    }
  }

private:
  // Emit the next word from the active uni-algo region; false (and the view
  // released) when it is exhausted.
  [[gnu::noinline]] bool viewNext() {
    while (it != view->end()) {
      // Capture the source span before the spelling or case rewrite.
      // `lowered` is a length-preserving ASCII-lowercased copy, so offsets
      // into it index the original value in Token::inputText(). The class stays
      // unknown: classifying here would be a second pass over every word, and
      // Token::wordClass() does it only for a filter that asks.
      std::string_view w = *it;
      token.setOffset((int) (w.data() - textBase),
                      (int) (w.data() + w.size() - textBase));
      ++it;
      w = normalizeWordApostrophes(w, apostropheBuf);
      if (fold == WordFold::NONE) {
        token.text = w;
        return true;
      }
      if (fold == WordFold::LOWERCASE) {
        token.text = applyLowercase(w, buf);
        return true;
      }
      token.text = applyNfkcCf(w, buf);
      if (token.text.empty()) continue;  // invisible words consume no position
      // Fused `fold`, exactly as AccentFoldFilter applies it after nfkc_cf
      // (including keeping a token that folds to empty). DFA tokens are
      // ASCII, which fold leaves alone, so only this path pays for it.
      if (fold == WordFold::NFKC_CF_ACCENTS && !isAscii(token.text)) {
        foldBuf = una::norm::to_unaccent_utf8(token.text);
        token.text = foldBuf;
      }
      return true;
    }
    view.reset();
    return false;
  }

  // Start the next region at the cursor: an ASCII span for the DFA or a
  // non-ASCII span for uni-algo. False at the end of the value.
  [[gnu::noinline]] bool nextRegion() {
    // skip ASCII whitespace to the next region start
    while (cur < valEnd && isAsciiWs((unsigned char) *cur)) cur++;
    if (cur >= valEnd) return false;
    // Find the next non-ASCII byte (SIMD scan, amortized: it is only
    // recomputed once the cursor passes it). Everything before the last safe
    // split ahead of it is pure ASCII and goes to the DFA as one region; the
    // DFA's output does not depend on where regions split as long as they
    // split at whitespace.
    if (nextHigh < cur) nextHigh = cur + ascii::findNonAscii(cur, (size_t) (valEnd - cur));
    if (nextHigh == valEnd) {
      dfaCur = cur;
      dfaEnd = valEnd;
      cur = valEnd;
      return true;
    }
    // Last safe split before nextHigh: a whitespace byte at or before
    // nextHigh - 2, so the byte after it is ASCII.
    ptrdiff_t split = (nextHigh - cur) - 2;
    while (split >= 0 && !isAsciiWs((unsigned char) cur[split])) split--;
    if (split >= 0) {
      dfaCur = cur;
      dfaEnd = cur + split;
      cur += split;
      return true;
    }
    // The region holding nextHigh extends to the next safe split after it
    // and is segmented by uni-algo, the fully conformant path.
    const char* rs = cur;
    const char* p = nextHigh;
    while (p < valEnd) {
      if (isAsciiWs((unsigned char) *p) && (p + 1 == valEnd || ((unsigned char) p[1] & 0x80) == 0)) break;
      p++;
    }
    cur = p;
    view.emplace(una::views::word_only::utf8(std::string_view(rs, (size_t) (p - rs))));
    it = view->begin();
    return true;
  }

  // Emit the next word from the active ASCII region; false when exhausted.
  bool asciiNext() {
    const char* s = dfaCur;
    const char* e = dfaEnd;
    for (;;) {
      // skip to the next word char
      while (s < e && !isWbWord(wbTable.cls[(unsigned char) *s])) s++;
      if (s >= e) {
        dfaCur = dfaEnd;
        return false;
      }
      const char* w = s;
      unsigned kinds = 0;  // WB_LET / WB_NUM set when the word has a letter / digit (WB_ENL too for '_')
      for (;;) {
        unsigned char k;
        while (s < e && isWbWord(k = wbTable.cls[(unsigned char) *s])) {
          kinds |= k;
          s++;
        }
        // a mid char continues the word iff bracketed by kind-matched word
        // chars (one-char lookahead; at region end a mid cannot join)
        if (s + 1 < e) {
          unsigned char m = wbTable.cls[(unsigned char) *s];
          if (m >= WB_MID_LET) {
            unsigned char prev = wbTable.cls[(unsigned char) s[-1]];
            unsigned char next = wbTable.cls[(unsigned char) s[1]];
            bool join = (m == WB_MID_BOTH) ? (prev == next && (prev == WB_LET || prev == WB_NUM))
                      : (m == WB_MID_LET)  ? (prev == WB_LET && next == WB_LET)
                                           : (prev == WB_NUM && next == WB_NUM);
            if (join) {
              s += 2;
              continue;
            }
          }
        }
        break;
      }
      if (kinds & (WB_LET | WB_NUM)) {
        token.text = std::string_view(w, (size_t) (s - w));
        token.setOffset((int) (w - textBase), (int) (s - textBase));
        // The scan already knows the class, so store it, after setOffset (which
        // resets it). ASCII letters are Latin; a digits-only word has no script.
        // Class and script in one 16-bit store (adjacent, little-endian: see Token).
        static constexpr uint16_t classes[4] = {0, asciiClass(WordClass::ALPHA, Script::LATIN),
                                                asciiClass(WordClass::NUMERIC, Script::COMMON),
                                                asciiClass(WordClass::ALNUM, Script::LATIN)};
        std::memcpy(&token.knownClass, &classes[kinds & 3], sizeof(uint16_t));
        dfaCur = s;
        return true;
      }
      // word-char run without any letter/digit (a bare "_"): not a word
    }
  }
};

// NFKC_CF as a standalone filter (for composing onto a non-fused tokenizer).
class NfkcCasefoldFilter : public TokenFilter {
  std::string buf;  // reusable output buffer; holds rewritten token bytes

public:
  NfkcCasefoldFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    // A dropped (all-ignorable) token takes no position of its own, but any
    // gap an upstream stage put before it still applies to the next token.
    int gap = 0;
    while (source().incrementToken()) {
      token.text = applyNfkcCf(token.text, buf);
      if (!token.text.empty()) {
        token.positionIncrement += gap;
        return true;
      }
      gap += token.positionIncrement - 1;
    }
    // Empty folds consume no position, but retain any upstream stop holes.
    // With no stop filter, gap stays zero and only this EOF branch is added.
    if (gap) token.finalPositionIncrement += gap;
    return false;
  }

  void normalizeTerm(std::string& term) override {
    TokenFilter::normalizeTerm(term);
    std::string scratch;
    std::string_view folded = applyNfkcCf(term, scratch);
    if (folded.data() != term.data()) term.assign(folded);
  }
};

// Accent/diacritic folding: strips combining marks so an accented letter matches
// its bare form (cafe-with-accent -> cafe, naive-with-diaeresis -> naive). Applied
// after nfkc_cf. Lossy and language-dependent (it conflates letters that are
// distinct in e.g. Swedish/Spanish), hence a separate opt-in. Accents are always
// non-ASCII in UTF-8, so pure-ASCII tokens pass through untouched (zero copy).
class AccentFoldFilter : public TokenFilter {
  std::string buf;  // reusable output buffer

public:
  AccentFoldFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;

    if (!isAscii(token.text)) {
      buf = una::norm::to_unaccent_utf8(token.text);
      token.text = buf;
    }
    return true;
  }

  void normalizeTerm(std::string& term) override {
    TokenFilter::normalizeTerm(term);
    for (unsigned char c : term) {
      if (c & 0x80) {
        term = una::norm::to_unaccent_utf8(term);
        return;
      }
    }
  }
};

}  // namespace

std::string_view applyLowercase(std::string_view in, std::string& buf) {
  size_t firstUpper = in.size();
  for (size_t i = 0; i < in.size(); i++) {
    unsigned char c = (unsigned char) in[i];
    if (c & 0x80) {
      // Full Unicode lowercase (default un-tailored casing); also lowercases
      // any ASCII uppercase preceding this byte.
      buf = una::cases::to_lowercase_utf8(in);
      return buf;
    }
    if (c >= 'A' && c <= 'Z' && firstUpper == in.size()) firstUpper = i;
  }
  if (firstUpper == in.size()) return in;  // pure lowercase ASCII: zero copy
  buf.assign(in);
  for (size_t i = firstUpper; i < buf.size(); i++) {
    char c = buf[i];
    if (c >= 'A' && c <= 'Z') buf[i] = (char) (c + ('a' - 'A'));
  }
  return buf;
}

std::unique_ptr<Tokenizer> makeReferenceWordTokenizer() {
  return std::make_unique<ReferenceWordTokenizer>();
}

std::unique_ptr<Tokenizer> makeUnicodeWordTokenizer() {
  return std::make_unique<StandardTokenizer>(WordFold::NONE);
}

std::unique_ptr<Tokenizer> makeStandardTokenizer(WordFold fold) {
  return std::make_unique<StandardTokenizer>(fold);
}

std::unique_ptr<TokenStream> makeNfkcCasefoldFilter(std::unique_ptr<TokenStream> source) {
  return std::make_unique<NfkcCasefoldFilter>(std::move(source));
}

std::unique_ptr<TokenStream> makeAccentFoldFilter(std::unique_ptr<TokenStream> source) {
  return std::make_unique<AccentFoldFilter>(std::move(source));
}

namespace {
class NfkcCfCharFilter : public CharFilter {
  std::string scratch;

  void filter() override {
    if (isAscii(input)) {
      if (std::none_of(input.begin(), input.end(), [](char c) { return c >= 'A' && c <= 'Z'; })) return;
      auto out = bytewiseOutput();
      ascii::lowerCopy(out.data(), input.data(), input.size());
      return;
    }
    if (applyNfkcCf(input, scratch) == input) return;
    // Split only at normalization-safe boundaries: a starter that cannot
    // compose backwards and has no leading NFKD non-starters. This preserves
    // Hangul composition, canonical reordering and stream-safe NFC behavior.
    // Mapping a changed normalization segment to its source span also handles
    // expansions, contractions, and reordered combining marks.
    size_t start = 0;
    auto emit = [&](size_t end) {
      auto part = input.substr(start, end - start);
      replace(start, end, applyNfkcCf(part, scratch));
      start = end;
    };
    auto decoded = una::views::utf8(input);
    for (auto it = decoded.begin(); it != decoded.end(); ++it) {
      uint32_t cp = (uint32_t) *it;
      auto mapping = nfkc_cf_data::lookup(cp).mapping;
      if (mapping) {
        std::string_view bytes((const char*) nfkc_cf_data::utf8 + (mapping & 0xFFFFFF),
                               (mapping >> 24) & 127);
        if (bytes.empty()) continue;
        cp = (uint32_t) *una::views::utf8(bytes).begin();
      }
      size_t offset = (size_t) (it.begin() - input.begin());
      if (offset > start && !(nfkc_cf_data::lookup(cp).props & 0x7FF)) emit(offset);
    }
    emit(input.size());
  }
};

} // namespace

std::unique_ptr<CharFilter> makeNfkcCfCharFilter() {
  return std::make_unique<NfkcCfCharFilter>();
}

TokenChain::TokenChain(Tokenizer& head, std::unique_ptr<TokenStream> tail, bool stateful,
                       std::vector<CharStage> cleanups, bool tokenLocal)
    : charStages(std::move(cleanups)), head(head), tail(std::move(tail)), stateful(stateful),
      tokenLocal(tokenLocal) {}

void TokenChain::setFilteredValue(std::string_view value) {
  if (value.size() > (size_t) std::numeric_limits<int>::max())
    throw std::length_error("Analysis input exceeds byte-offset limit");
  for (auto& stage : charStages) value = stage.filter->apply(value);
  head.setValue(value);
}

void TokenChain::normalizeCharFilters(std::string& term) {
  std::string_view value = term;
  for (auto& stage : charStages) {
    if (stage.normalizing) value = stage.filter->apply(value);
  }
  if (value.data() != term.data()) term.assign(value);
}

int TokenChain::sourceOffset(int offset, bool isEnd) {
  for (auto it = charStages.rbegin(); it != charStages.rend(); ++it)
    offset = it->filter->correctOffset(offset, isEnd);
  return offset;
}

int TokenChain::tokenStartBefore(size_t offset) {
  head.reset();
  int start = -1;
  while (head.incrementToken()) {
    int next = getToken().startOffset;
    if ((size_t)sourceOffset(next, false) >= offset) break;
    start = next;
  }
  return start;
}

// ---------------------------------------------------------------------------
// Component registry

namespace {

std::unique_ptr<Tokenizer> makeWhitespaceTokenizer() { return std::make_unique<WhitespaceTokenizer>(); }
std::unique_ptr<Tokenizer> makeKeywordTokenizer() { return std::make_unique<KeywordTokenizer>(); }
std::unique_ptr<TokenStream> makeLowercaseFilter(std::unique_ptr<TokenStream> source) {
  return std::make_unique<LowercaseFilter>(std::move(source));
}

class EnglishPossessiveFilter : public TokenFilter {
public:
  EnglishPossessiveFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    token.text = removeEnglishPossessive(token.text);
    return true;
  }

  // Like stemming, possessive removal is analysis-only, not normalization.
};

std::unique_ptr<TokenStream> makeEnglishPossessiveFilter(std::unique_ptr<TokenStream> source) {
  return std::make_unique<EnglishPossessiveFilter>(std::move(source));
}

template <bool Possessive>
class KStemFilter : public TokenFilter {
  KStemmer stemmer;
public:
  KStemFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    token.text = stemmer.stem<Possessive>(token.text);
    return true;
  }

  // Inherit normalization forwarding: multiterm input is folded, never stemmed.
};

std::unique_ptr<TokenFilterFactory> kstemFilter(const api::AnalyzerComponent& def) {
  struct Factory : TokenFilterFactory {
    bool possessive = true;

    std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
      if (possessive) return std::make_unique<KStemFilter<true>>(std::move(source));
      return std::make_unique<KStemFilter<false>>(std::move(source));
    }
  };
  auto factory = std::make_unique<Factory>();
  factory->name = std::string(def.name);
  factory->version = "1";  // Includes the KStem word list.
  factory->normalizing = false;
  factory->tokenLocal = true;
  for (const auto& [key, value] : def.params) {
    if (key != "possessive") {
      throw std::invalid_argument("filter 'kstem': unknown parameter '" + std::string(key) +
                                  "'; valid parameters: possessive");
    }
    auto* flag = std::get_if<bool>(&value->kind);
    if (!flag) throw std::invalid_argument("filter 'kstem': parameter 'possessive' must be a boolean");
    factory->possessive = *flag;
  }
  return factory;
}

void requireNoParams(const api::AnalyzerComponent& def, std::string_view kind) {
  if (def.params.empty()) return;
  std::string got;
  for (const auto& [key, val] : def.params) {
    if (!got.empty()) got += ", ";
    got += key;
  }
  throw std::invalid_argument(std::string(kind) + " '" + std::string(def.name) +
                              "' takes no parameters (got: " + got + ")");
}

// A parameterless tokenizer / filter: any params are rejected and create()
// forwards to the plain constructor function Make.  Stateful marks a stage
// that buffers across tokens (see TokenStreamFactory::stateful).
template <std::unique_ptr<Tokenizer> (*Make)(), bool Stateful = false>
std::unique_ptr<const TokenizerFactory> plainTokenizer(const api::AnalyzerComponent& def, std::string version) {
  requireNoParams(def, "tokenizer");
  struct Factory : TokenizerFactory {
    std::unique_ptr<Tokenizer> create() const override { return Make(); }
  };
  auto factory = std::make_unique<Factory>();
  factory->name = std::string(def.name);
  factory->version = std::move(version);
  factory->stateful = Stateful;
  factory->tokenLocal = true;
  return factory;
}

template <std::unique_ptr<TokenStream> (*Make)(std::unique_ptr<TokenStream>),
          bool Normalizing = true, bool Stateful = false>
std::unique_ptr<TokenFilterFactory> plainFilter(const api::AnalyzerComponent& def, std::string version) {
  requireNoParams(def, "filter");
  struct Factory : TokenFilterFactory {
    std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
      return Make(std::move(source));
    }
  };
  auto factory = std::make_unique<Factory>();
  factory->name = std::string(def.name);
  factory->version = std::move(version);
  factory->stateful = Stateful;
  factory->normalizing = Normalizing;
  factory->tokenLocal = true;
  return factory;
}

struct StopWordHash {
  using is_transparent = void;
  size_t operator()(std::string_view word) const noexcept { return std::hash<std::string_view>{}(word); }
};
using StopWords = boost::unordered_flat_set<std::string, StopWordHash, std::equal_to<>>;

class StopFilter : public TokenFilter {
  std::shared_ptr<const StopWords> words;
public:
  StopFilter(std::unique_ptr<TokenStream> source, std::shared_ptr<const StopWords> words)
      : TokenFilter(std::move(source)), words(std::move(words)) {}

  void reset() override {
    TokenFilter::reset();
    token.finalPositionIncrement = 0;
  }

  bool incrementToken() override {
    int skipped = 0;
    while (source().incrementToken()) {
      if (!words->contains(token.text) || token.startOffset == token.keepStopAt) {
        token.positionIncrement += skipped;
        return true;
      }
      skipped += token.positionIncrement;
    }
    // Each stop stage contributes only its own pending holes. Token::clear()
    // leaves this stream attribute intact as exhaustion propagates downstream.
    token.finalPositionIncrement += skipped;
    return false;
  }
};

std::unique_ptr<TokenFilterFactory> stopFilter(const api::AnalyzerComponent& def) {
  struct Factory : TokenFilterFactory {
    std::vector<std::string> authored;
    std::shared_ptr<const StopWords> words;

    void prepare(TokenChain& preceding, InvalidStopWords invalidStopWords) override {
      auto normalized = std::make_shared<StopWords>();
      auto source = std::move(authored);
      normalized->reserve(source.size());
      for (const auto& word : source) {
        preceding.setValue(word);
        preceding.reset();
        size_t count = 0;
        std::string text;
        while (preceding.tail->incrementToken()) {
          if (++count == 1) text.assign(preceding.getToken().text);
        }
        if (count != 1) {
          auto message = fmt::format("filter 'stop': word '{}' produced {} tokens; expected exactly one", word, count);
          if (invalidStopWords == InvalidStopWords::REJECT) throw std::invalid_argument(message);
          LOG_WARN("Dropping stored stop word: {}", message);
          continue;
        }
        normalized->insert(std::move(text));
      }
      words = std::move(normalized);
    }

    std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
      return std::make_unique<StopFilter>(std::move(source), words);
    }
  };
  auto factory = std::make_unique<Factory>();
  factory->name = def.name;
  factory->version = "1";
  factory->stateful = true;
  factory->tokenLocal = true;
  auto add = [&](std::string_view word) {
    factory->authored.emplace_back(word);
  };
  for (const auto& [key, value] : def.params) {
    if (key != "words") throw std::invalid_argument("filter 'stop': unknown parameter '" + std::string(key) +
                                                  "'; valid parameters: words");
    if (auto* list = std::get_if<api::ArrStr>(&value->kind)) {
      for (auto word : list->v) add(word);
    } else if (auto* list = std::get_if<api::ArrVal>(&value->kind)) {
      for (const auto& item : list->v) {
        auto* word = std::get_if<std::string_view>(&item.kind);
        if (!word) throw std::invalid_argument("filter 'stop': words must be a list of strings");
        add(*word);
      }
    } else {
      throw std::invalid_argument("filter 'stop': words must be a list of strings");
    }
  }
  if (factory->authored.empty())
    throw std::invalid_argument("filter 'stop': words is required and must be a non-empty list of strings");
  return factory;
}

}  // namespace

std::string AnalysisRegistry::unicodeAnalysisVersion(std::string_view version) {
  return fmt::format("{}/{}", version, UNI_ALGO_UNICODE_VERSION);
}

void AnalysisRegistry::registerBuiltins() {
  addTokenizer("whitespace", [](const auto& def) { return plainTokenizer<makeWhitespaceTokenizer>(def, "1"); });
  addTokenizer("keyword", [](const auto& def) { return plainTokenizer<makeKeywordTokenizer>(def, "1"); });
  // unicode_word carries a segmentation cursor and rebuilds it in reset().
  addTokenizer("unicode_word", [](const auto& def) {
    return plainTokenizer<makeUnicodeWordTokenizer, true>(def, unicodeAnalysisVersion("1"));
  });
  addFilter("lowercase", [](const auto& def) {
    return plainFilter<makeLowercaseFilter>(def, unicodeAnalysisVersion("1"));
  });
  addFilter("nfkc_cf", [](const auto& def) {
    return plainFilter<makeNfkcCasefoldFilter>(def, unicodeAnalysisVersion("1"));
  });
  addFilter("fold", [](const auto& def) {
    return plainFilter<makeAccentFoldFilter>(def, unicodeAnalysisVersion("1"));
  });
  addFilter("english_possessive", [](const auto& def) {
    return plainFilter<makeEnglishPossessiveFilter, false>(def, "1");
  });
  addFilter("kstem", kstemFilter);
  addFilter("stop", stopFilter);
  registerBuiltinCharFilters();

  api::AnalyzerComponent unicodeWord;
  unicodeWord.name = "unicode_word";
  api::AnalyzerComponent nfkc, fold, kstem;
  nfkc.name = "nfkc_cf";
  fold.name = "fold";
  kstem.name = "kstem";
  api::AnalyzerDef standard;
  standard.tokenizer = unicodeWord;
  std::array<api::AnalyzerComponent, 1> standardFilters{nfkc};
  standard.filters = standardFilters;
  addAnalyzer("standard", standard);
  api::AnalyzerDef english;
  english.tokenizer = unicodeWord;
  std::array<api::AnalyzerComponent, 3> englishFilters{nfkc, fold, kstem};
  english.filters = englishFilters;
  addAnalyzer("english", english);
  api::AnalyzerDef whitespace;
  whitespace.tokenizer.emplace().name = "whitespace";
  addAnalyzer("whitespace", whitespace);
  api::AnalyzerDef keyword;
  keyword.tokenizer.emplace().name = "keyword";
  addAnalyzer("keyword", keyword);
}

std::unique_ptr<const TokenizerFactory> makeTokenizerFactory(const api::AnalyzerComponent& def) {
  return globalAnalysisRegistry().makeTokenizer(def);
}

std::unique_ptr<TokenFilterFactory> makeTokenFilterFactory(const api::AnalyzerComponent& def) {
  return globalAnalysisRegistry().makeFilter(def);
}

std::unique_ptr<const CharFilterFactory> makeCharFilterFactory(const api::AnalyzerComponent& def) {
  return globalAnalysisRegistry().makeCharFilter(def);
}

std::shared_ptr<const Analyzer> Analyzer::compile(const api::AnalyzerDef& def, InvalidStopWords invalidStopWords) {
  return compile(def, globalAnalysisRegistry(), invalidStopWords);
}

std::shared_ptr<const Analyzer> Analyzer::compile(const api::AnalyzerDef& authored, const AnalysisRegistry& registry,
                                                  InvalidStopWords invalidStopWords) {
  api::AnalyzerDef def = authored;
  std::string presetName;
  if (!authored.name.empty()) {
    if (authored.tokenizer || !authored.filters.empty()) {
      throw std::invalid_argument("analyzer '" + std::string(authored.name) +
                                  "' is a named analyzer; it takes no tokenizer or filters");
    }
    if (authored.char_filters.empty()) {
      if (const auto& compiled = registry.compiledAnalyzer(authored.name)) return compiled;
    }
    const api::AnalyzerDef* preset = registry.findAnalyzer(authored.name);
    if (!preset) throw std::invalid_argument(registry.unknownAnalyzerMessage(authored.name));
    // char_filters next to a name replace the preset's, as they do when a
    // field sets only char_filters under an inherited analyzer.
    def = *preset;
    if (!authored.char_filters.empty()) def.char_filters = authored.char_filters;
    presetName = std::string(authored.name);
  }
  api::AnalyzerComponent whitespace;
  whitespace.name = "whitespace";
  auto tokenizer = registry.makeTokenizer(def.tokenizer.has_value() ? *def.tokenizer : whitespace);
  std::vector<std::unique_ptr<const CharFilterFactory>> cleanups;
  for (const auto& filter : def.char_filters) cleanups.push_back(registry.makeCharFilter(filter));
  std::vector<TokenChain::CharStage> stages;
  for (const auto& factory : cleanups) stages.push_back({factory->create(), factory->normalizing});
  auto head = tokenizer->create();
  auto& headRef = *head;
  TokenChain preceding(headRef, std::move(head), tokenizer->stateful, std::move(stages));
  std::vector<std::unique_ptr<const TokenFilterFactory>> filters;
  filters.reserve(def.filters.size());
  for (const auto& filter : def.filters) {
    auto factory = registry.makeFilter(filter);
    factory->prepare(preceding, invalidStopWords);
    preceding.stateful = preceding.stateful || factory->stateful;
    preceding.tail = factory->create(std::move(preceding.tail));
    filters.push_back(std::move(factory));
  }
  api::AnalyzerDef effective = def;
  if (!effective.tokenizer) effective.tokenizer = whitespace;
  std::string json;
  if (!api::write_json(effective, json)) throw std::runtime_error("Cannot serialize analyzer");
  // Sort parameter objects recursively; filter order remains semantic.
  glz::generic_sorted_u64 value;
  if (glz::read_json(value, json)) throw std::runtime_error("Cannot canonicalize analyzer");
  // Give the empty chain the same representation everywhere.
  if (def.filters.empty()) value["filters"] = glz::generic_sorted_u64::array_t{};
  if (def.char_filters.empty()) value["char_filters"] = glz::generic_sorted_u64::array_t{};
  if (glz::write_json(value, json)) throw std::runtime_error("Cannot serialize canonical analyzer");
  return std::shared_ptr<const Analyzer>(new Analyzer(std::move(tokenizer), std::move(filters), std::move(cleanups),
                                                      std::move(json), std::move(presetName), effective));
}

static uint64_t fingerprintComponents(const Analyzer& analyzer, const api::AnalyzerDef& def) {
  std::string bytes;
  auto append = [&](std::string_view part) {
    fmt::format_to(std::back_inserter(bytes), "{}:{}", part.size(), part);
  };
  auto size = [&](size_t count) { fmt::format_to(std::back_inserter(bytes), "{}:", count); };
  std::vector<std::byte> wire;
  // JSON loses distinctions such as bytes versus strings. Sort parameter maps
  // recursively and use the typed wire encoding for the other values.
  auto parameter = [&](this const auto& self, const api::Val& val) -> void {
    bytes.push_back((char)val.kind.index());
    if (auto* object = std::get_if<api::Map>(&val.kind)) {
      std::vector entries(object->fields.begin(), object->fields.end());
      std::ranges::sort(entries, {}, [](const auto& entry) { return entry.first; });
      size(entries.size());
      for (const auto& [key, value] : entries) {
        append(key);
        self(*value);
      }
    } else if (auto* array = std::get_if<api::ArrVal>(&val.kind)) {
      size(array->v.size());
      for (const auto& item : array->v) self(item);
    } else {
      if (!api::encode(val, wire)) throw std::runtime_error("Cannot serialize analysis parameter");
      size(wire.size());
      if (!wire.empty()) bytes.append((const char*)wire.data(), wire.size());
    }
  };
  auto component = [&](const api::AnalyzerComponent& c, const auto& factory) {
    if (factory.version.empty()) return false;
    append(c.name);
    append(factory.version);
    parameter(api::Val{api::Map{c.params}});
    return true;
  };
  if (!component(*def.tokenizer, *analyzer.tokenizer)) return 0;
  size(def.char_filters.size());
  for (size_t i = 0; i < def.char_filters.size(); ++i)
    if (!component(def.char_filters[i], *analyzer.charFilters[i])) return 0;
  size(def.filters.size());
  for (size_t i = 0; i < def.filters.size(); ++i)
    if (!component(def.filters[i], *analyzer.filters[i])) return 0;
  return std::max(uint64_t{1}, XXH3_64bits(bytes.data(), bytes.size()));
}

static uint64_t nextUnversionedAnalysisIdentity() {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

Analyzer::Analyzer(std::unique_ptr<const TokenizerFactory> tok,
                   std::vector<std::unique_ptr<const TokenFilterFactory>> fs,
                   std::vector<std::unique_ptr<const CharFilterFactory>> cs, std::string canonical,
                   std::string presetName, const api::AnalyzerDef& def)
    : canonical(std::move(canonical)), tokenizer(std::move(tok)),
      filters(std::move(fs)), charFilters(std::move(cs)), presetName(std::move(presetName)),
      fusedHead(tokenizer->name == "unicode_word" && !filters.empty() && filters[0]->name == "nfkc_cf"),
      fusedFold(fusedHead && filters.size() > 1 && filters[1]->name == "fold"),
      fusedLowercase(tokenizer->name == "unicode_word" && !filters.empty() && filters[0]->name == "lowercase"),
      stateful(tokenizer->stateful ||
               std::any_of(filters.begin(), filters.end(), [](const auto& f) { return f->stateful; })),
      tokenLocal(charFilters.empty() && tokenizer->tokenLocal &&
                 std::ranges::all_of(filters, [](const auto& f) { return f->tokenLocal; })),
      componentFingerprint(fingerprintComponents(*this, def)),
      localIdentity(componentFingerprint ? 0 : nextUnversionedAnalysisIdentity()) {}

uint64_t Analyzer::fingerprint(TermPolicy longTerms) const {
  if (!componentFingerprint) return 0;
  const uint8_t walk[] = {TextTokenWalk::VERSION, (uint8_t)longTerms};
  return std::max(uint64_t{1}, XXH3_64bits_withSeed(walk, sizeof(walk), componentFingerprint));
}

std::unique_ptr<TokenChain> Analyzer::createChain() const {
  std::unique_ptr<Tokenizer> head =
      fusedHead ? makeStandardTokenizer(fusedFold ? WordFold::NFKC_CF_ACCENTS : WordFold::NFKC_CF)
      : fusedLowercase ? makeStandardTokenizer(WordFold::LOWERCASE)
      : tokenizer->create();
  auto& headRef = *head;
  std::unique_ptr<TokenStream> tail = std::move(head);
  for (size_t i = fusedFold ? 2 : fusedHead || fusedLowercase ? 1 : 0; i < filters.size(); i++) {
    tail = filters[i]->create(std::move(tail));
  }
  std::vector<TokenChain::CharStage> cleanups;
  for (const auto& factory : charFilters) cleanups.push_back({factory->create(), factory->normalizing});
  return std::make_unique<TokenChain>(headRef, std::move(tail), stateful, std::move(cleanups), tokenLocal);
}

}  // namespace luxir
