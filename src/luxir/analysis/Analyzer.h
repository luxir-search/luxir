// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>
#include <vector>
#include <cstdint>
#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include "luxir/util/luxir_util.h"
#include "luxir/analysis/CharFilter.h"

namespace luxir {

// A Token is a borrowed view, not an owner. `text` points at bytes that live in
// the source value, in a producing filter's private reusable buffer, or in a
// static dictionary. The Token just points.
//
// The contract every filter in a chain must obey:
//   * read-only  - never write the bytes at `text`. To "change the text", a
//                  rewriting filter copies into its own buffer and repoints
//                  `text` at it. This protects both the caller's source value
//                  and every upstream filter's output buffer (no aliasing).
//   * transient  - `text` is valid only for the current token. It is invalidated
//                  by the next incrementToken()/reset()/end() on the chain. A
//                  buffering filter (shingles, CJK bigram) that needs to retain a
//                  token past the current pull must copy the bytes out.
// `text` (a string_view) is itself an attribute: the only way to change the
// token's text is to reassign it. The other attributes below sit in the same
// mutable bag.
//
// Every attribute lives in the one shared Token, so a filter that rewrites or
// drops tokens in place forwards the others untouched; the built-in filters
// do exactly that. A filter that buffers tokens past the current pull (shingles,
// CJK bigram) must save the attributes it wants back with the bytes, and restore
// them when it re-emits.

// The character class of a word, from the general categories of its code
// points: letters are L* (ideographs included) and numbers are N* (so U+2163
// ROMAN NUMERAL FOUR is numeric). Marks, symbols and punctuation inside a word
// count as neither.
enum class WordClass : uint8_t {
  UNKNOWN = 0,  // not computed (Token::knownClass only)
  ALPHA,        // letters, no digits
  NUMERIC,      // digits, no letters
  ALNUM,        // letters and digits
  OTHER         // neither (emoji, ...)
};

// The Unicode script of a word: that of its first letter that has one (a
// mixed-script word reports its first). COMMON for a word with no letter, such
// as digits, or whose letters belong to no script. UNKNOWN only as
// Token::knownScript, before it is computed. Scripts beyond this short list are
// OTHER; scriptOf() is the full per-code-point lookup behind it.
enum class Script : uint8_t {
  UNKNOWN = 0,
  COMMON,
  LATIN,
  HAN,
  HIRAGANA,
  KATAKANA,
  HANGUL,
  THAI,
  ARABIC,
  CYRILLIC,
  GREEK,
  OTHER
};

// The script of one code point; COMMON for characters that belong to no
// script (digits, punctuation, symbols) or inherit one (combining marks).
Script scriptOf(char32_t cp);
const char* scriptName(Script script);
const char* wordClassName(WordClass wordClass);

struct WordClassification {
  WordClass wordClass;
  Script script;
  bool operator==(const WordClassification&) const = default;
};

// The class and script of the UTF-8 bytes `word`, never UNKNOWN (no letter or
// digit is OTHER / COMMON). Token::wordClass() and Token::script() apply it to
// the token's input word; a filter calls it directly to classify other bytes,
// such as the token.text it rewrote.
WordClassification classifyWord(std::string_view word);

// The number of code points, or nullopt when the bytes are not valid UTF-8.
std::optional<size_t> codePointCount(std::string_view text);

class Token {
public:
  std::string_view text;
  int positionIncrement; // increment from the previous token's position
  // Number of positions the token spans (Lucene's PositionLengthAttribute: the
  // arc length in the token graph, 1 for an ordinary token, 2 for a synonym
  // covering two source words). It, knownClass and knownScript sit next to
  // positionIncrement so clear() is one 8-byte store; a graph never needs more
  // than 65535 positions. Nothing reads it yet: postings keep only each term's
  // start position (as in Lucene), and phrase queries are built from position
  // increments alone.
  uint16_t positionLength;
  // The class and script of the input word (inputText()), or UNKNOWN when
  // nobody has computed them yet: a cache that wordClass() and script() fill on
  // first read. A tokenizer stores them only where its scan already knows them
  // (unicode_word's ASCII path), after setOffset(), which resets them. Read them
  // through wordClass() and script().
  WordClass knownClass;
  Script knownScript;
  int startOffset; // byte offset into the tokenizer input of current token
  int endOffset;   // end offset (exclusive) into the tokenizer input
  // Stream state, deliberately untouched by clear(). Stop filters reset this
  // per value and accumulate trailing holes when exhaustion reaches them.
  int finalPositionIncrement = 0;
  // Stream state set by Tokenizer::setValue: the start of the tokenizer input
  // for the current value (after char filters), which the offsets index. Valid
  // while the chain analyzes that value.
  const char* input = nullptr;

  void clear() {
    // Offsets are deliberately not reset here: every emit path sets them, so
    // zeroing first would just be a dead store on the hot path. The four
    // fields that do reset are adjacent and written as one 8-byte store:
    // increment 1, length 1, knownClass and knownScript UNKNOWN (zero).
    uint64_t defaults = 1 | (1ULL << 32);
    std::memcpy(&positionIncrement, &defaults, sizeof defaults);
  }

  // Record the [start, end) span in tokenizer input bytes. Token filters
  // preserve it when rewriting text. With char filters, sourceOffset() maps
  // this span back to the original value only when an offset consumer needs it.
  // A new span is a new input word, so the cached class and script reset; a
  // filter that splits or merges tokens moves them with setOffset, never by
  // assigning the offsets directly.
  void setOffset(int start, int end) {
    startOffset = start;
    endOffset = end;
    knownClass = WordClass::UNKNOWN;
    knownScript = Script::UNKNOWN;
  }

  // The input word: the tokenizer input bytes the token was cut from. Token
  // filters rewrite `text`, never this.
  std::string_view inputText() const {
    return std::string_view(input + startOffset, (size_t) (endOffset - startOffset));
  }

  // The class and script of the input word, computed on the first read and
  // cached in knownClass / knownScript. Describes the input word, not `text`:
  // U+2163 folded to "iv" by nfkc_cf is still NUMERIC (classifyWord(text) says
  // ALPHA / LATIN).
  WordClass wordClass() {
    if (knownClass == WordClass::UNKNOWN) classify();
    return knownClass;
  }
  Script script() {
    if (knownScript == Script::UNKNOWN) classify();
    return knownScript;
  }

private:
  void classify();  // classifyWord(inputText()) into knownClass and knownScript
};
static_assert(sizeof(Token) == 48, "Token size changed; review its layout and clear()");
static_assert(std::endian::native == std::endian::little && offsetof(Token, positionLength) == offsetof(Token, positionIncrement) + 4 &&
              offsetof(Token, knownScript) == offsetof(Token, positionLength) + 3 && (int) WordClass::UNKNOWN == 0 &&
              (int) Script::UNKNOWN == 0, "Token::clear() writes its defaults as one 8-byte store");


// A pull-based stream of Tokens. The whole chain shares a single Token object
// (held by the head Tokenizer); each stage repoints its `text`/attributes in
// place. TokenChain manages reset() / incrementToken()* / end():
//   * reset()           - prepare to emit tokens for a fresh value. The head's
//                         input is supplied separately via Tokenizer::setValue.
//                         Defaults to no-op (and non-forwarding); only stateful
//                         (buffering) filters need to override it.
//   * incrementToken()  - advance to the next token, returning false at the end.
//   * TokenChain::end()  - after exhaustion, read the final position increment
//                         once per value. Stages contribute on exhaustion, so
//                         reading it needs no virtual walk through the chain.
class TokenStream {
protected:
  Token &token;
public:
  TokenStream(Token &tok) : token(tok) {
  }

  virtual ~TokenStream() = default;

  Token &getToken() { return token; }

  // Prepare the stream to emit tokens for a fresh value. Default no-op: the
  // common whitespace+lowercase chain holds no cross-token state, so there is
  // nothing to reset (the head cursor is reset by setValue). Stateful filters
  // override to clear their buffers; see TokenFilter::reset for forwarding.
  virtual void reset() {}

  virtual bool incrementToken() = 0;

  // Normalize a single term's bytes IN PLACE the way this stage transforms
  // token text, without segmentation (the Lucene Analyzer::normalize
  // lineage): case/character folds apply, word-boundary decisions do not.
  // For multiterm query input - prefix and fuzzy terms (and term-range
  // endpoints when those land) never go through tokenization, but must still
  // fold the way indexed terms were folded or a capitalized prefix silently
  // matches nothing.  Default identity; rewriting filters (and tokenizers
  // with a fused fold) override.  See TokenFilter::normalizeTerm for
  // forwarding.  Cold path: per-call std::string allocation is fine.
  virtual void normalizeTerm(std::string& term) { unused(term); }
};

class Tokenizer : public TokenStream {
protected:
  // Private scan cursors. These move forward through the source as we carve out
  // tokens; each token is published as a string_view into [tokStart, start_).
  const char *start_ = nullptr;
  const char *end_ = nullptr;
  // Start of the current value. start_ advances as we scan, so token offsets are
  // measured against this fixed origin rather than the moving cursor.
  const char *base_ = nullptr;
  Token token;
public:
  Tokenizer() : TokenStream(token) {}

  // The value must outlive the analysis. It is treated as read-only: under the
  // borrow contract no stage writes through these bytes.
  void setValue(std::string_view val) {
    start_ = val.data();
    end_ = start_ + val.size();
    base_ = start_;
    token.input = start_;
  }
};


class TokenFilter : public TokenStream {
  std::unique_ptr<TokenStream> tokSource;
public:
  TokenFilter(std::unique_ptr<TokenStream> source) : TokenStream(source->getToken()), tokSource(std::move(source)) {
  }

  TokenStream& source() { return *tokSource; }

  // Forward reset() source-ward so a reset propagates to every stage. This is
  // only invoked when the chain actually contains a stateful filter (see
  // TokenChain::reset); the common stateless chain skips it entirely.
  void reset() override { tokSource->reset(); }

  // Forward normalizeTerm source-ward so every stage sees the term in chain
  // order. A rewriting filter overrides, calls this first, then applies its
  // own fold.
  void normalizeTerm(std::string& term) override { tokSource->normalizeTerm(term); }
};

// Splits the source on ASCII whitespace, viewing the source bytes directly (no
// copy). Under the borrow contract the tokenizer never needs a writable buffer:
// each token is a string_view into the source, and any rewriting happens later
// in a filter's own buffer.
class WhitespaceTokenizer : public Tokenizer {

  // increments over a single whitespace char.
  // assumes ptr is less than end
  // after returning ptr may be equal to end
  static bool incrementOverWhitespace(const char*& ptr, const char* end) {
    unused(end); // we don't check multiple bytes yet
    char ch = *ptr;
    // all whitespace chars are either less than ' ' or take up more than one UTF8 byte, so the first byte will be negative!
    // this does rely on char being signed
    if ((signed char) ch > (signed char) ' ') return false;
    if (ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r') {
      ++ptr;
      return true;
    }  // use the shift-trick here?

    // TODO: 0xA0 (non-breaking space) and the other unicode space chars (or java space chars)
    return false;
  }

public:
  WhitespaceTokenizer() : Tokenizer() {
  }

  virtual bool incrementToken() override {
    // first reset the token state
    token.clear();

    // first eat whitespace
    do {
      if (start_ >= end_) return false;
    } while (incrementOverWhitespace(start_, end_));

    // first non-whitespace, guaranteed to have start_ < end_
    const char* mystart = start_;

    // Going to the next character may place us on the second octet of a UTF8 sequence.
    // That's OK as long as our incrementOverWhitespace routine can handle that.
    // It's also guaranteed that this first character is not whitespace, so we don't need
    // to correctly match higher code points for whitespace.
    start_++;

    for (;;) {
      const char* myend = start_;
      if (start_ >= end_ || incrementOverWhitespace(start_, end_)) {
        // If we hit whitespace, we will have already skipped over the first whitespace char for the next call
        token.text = std::string_view(mystart, (size_t) (myend - mystart));
        token.setOffset((int) (mystart - base_), (int) (myend - base_));
        return true;
      }
      start_++;
    }
  }

  // An inlineable push version for performance experimentation
  template<class Sink>
  inline static void process(const char *val, int len, Sink sink) {
    const char *end = val + len;

    for (;;) {
      // first eat whitespace
      do {
        if (val >= end) return;
      } while (incrementOverWhitespace(val, end));

      const char *start = val;

      // find end of current token
      while (val < end && !incrementOverWhitespace(val, end)) {
        val++;  // TODO: an incrementIsWhitespace that always increments over a UTF8 code point and returns if it was whitespace or not?
      }

      // TODO: should sink return a boolean to continue or break out?
      sink(start, (int) (val - start));
    }
  }
};


// KeywordTokenizer passes the entire input as a single token
class KeywordTokenizer : public Tokenizer {
public:
  KeywordTokenizer() : Tokenizer() {}

  virtual bool incrementToken() override {
    // setValue repositions start_ at the value, so start_ >= end_ both signals
    // an empty value and marks the single token as already consumed.
    if (start_ >= end_) return false;
    token.clear();
    token.text = std::string_view(start_, (size_t) (end_ - start_));
    token.setOffset((int) (start_ - base_), (int) (end_ - base_));
    start_ = end_;  // consumed
    return true;
  }
};


// Lowercase `in`, using `buf` as scratch only when a rewrite is needed. Returns
// a view of the result - `in` itself when already lowercase (zero copy). Pure
// ASCII is handled bytewise; any non-ASCII byte routes through uni-algo's full
// Unicode lowercase (defined in Analyzer.cpp to keep uni-algo's heavy headers
// out of this widely-included header).
std::string_view applyLowercase(std::string_view in, std::string& buf);

// Unicode lowercase, and nothing else: unlike nfkc_cf it does no normalization,
// so compatibility forms and canonical equivalence are left alone - the
// whitespace family's "touch nothing but case" filter. Rewriting filters obey
// the read-only contract: rather than writing the source bytes in place, it
// copies the token into its own reusable buffer and repoints. Pure-lowercase
// tokens pass through with zero copy.
class LowercaseFilter : public TokenFilter {
  std::string buf; // reusable output buffer; the borrowed bytes live here after a rewrite
public:
  LowercaseFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    std::string_view folded = applyLowercase(token.text, buf);
    if (folded.data() != token.text.data()) token.text = folded;
    return true;
  }

  void normalizeTerm(std::string& term) override {
    TokenFilter::normalizeTerm(term);
    std::string scratch;
    std::string_view folded = applyLowercase(term, scratch);
    if (folded.data() != term.data()) term.assign(folded);
  }
};

// UAX#29 word-boundary tokenizer and NFKC_CF (toNFKC_Casefold) fold filter, built
// on pinned Unicode 15.1.0 tables and uni-algo NFC. NFKC_CF removes default-
// ignorables; empty tokens are dropped without a position gap. NFC is stream-
// safe (CGJ after 30 NFKD non-starters), so adversarial runs can differ from ICU
// but remain deterministic and idempotent. Defined in Analyzer.cpp so uni-algo's
// headers and the generated tables stay out of this widely-included header. The unicode_word tokenizer is stateful (it
// carries a segmentation cursor and rebuilds it in reset()), so a chain using it
// must be constructed with stateful=true.
std::unique_ptr<Tokenizer> makeUnicodeWordTokenizer();
std::unique_ptr<TokenStream> makeNfkcCasefoldFilter(std::unique_ptr<TokenStream> source);
// The leading case filter a unicode_word tokenizer fuses: lowercase, nfkc_cf,
// or nfkc_cf followed by fold (the _t chain).
enum class WordFold : uint8_t { NONE, LOWERCASE, NFKC_CF, NFKC_CF_ACCENTS };
// unicode_word with its case filter in one stage. createAnalyzer swaps this in
// when it sees unicode_word followed by lowercase or nfkc_cf, so those chains
// avoid the extra filter hop. Equivalent output (see AnalysisTest).
std::unique_ptr<Tokenizer> makeStandardTokenizer(WordFold fold = WordFold::NFKC_CF);
// unicode_word straight over uni-algo, without the ASCII fast paths: the
// conformance oracle for tests.
std::unique_ptr<Tokenizer> makeReferenceWordTokenizer();
// Accent/diacritic folding (cafe == cafe-with-accent). Lossy and language-
// dependent, so it is a separate opt-in filter applied after nfkc_cf.
std::unique_ptr<TokenStream> makeAccentFoldFilter(std::unique_ptr<TokenStream> source);

class AnalysisRegistry;
namespace api { struct AnalyzerComponent; struct AnalyzerDef; }  // authored definitions (api/luxir_types.hpp)

// Absolute positions include removed tokens and the gap between values.
struct TextPosition {
  static constexpr int GAP = 100;
  int64_t current = -1;

  int64_t step(int increment) { return current += increment; }
};

// Component factories, Lucene's TokenizerFactory / TokenFilterFactory split:
// one factory per configured component, built ONCE per compiled definition
// (at registry freeze for a named analyzer, at schema build otherwise) from
// the authored name + params by the registry below, creating a fresh
// non-thread-safe stage per chain.  Expensive shared state (a stop set, a
// synonym map) belongs in the factory, which the compiled Analyzer below
// shares across every field using that definition; chains are never shared.
class TokenStreamFactory {
public:
  std::string name;       // registry name, e.g. "unicode_word", "lowercase"
  bool stateful = false;  // the stage buffers state across tokens; a chain containing one must reset() per value
  // Each position has at most one token. Spans are nonempty, ordered, disjoint
  // and on character boundaries; a filter keeps or drops a token, never changes
  // its span. Analyzing a value from its start or any token's start, up to any
  // later token's start or the end, gives the tokens of the whole walk there.
  // Only a slice that starts at a token may change that token's increment.
  bool tokenLocal = false;
  virtual ~TokenStreamFactory() = default;
};

class TokenizerFactory : public TokenStreamFactory {
public:
  virtual std::unique_ptr<Tokenizer> create() const = 0;
};

class TokenChain;

// Stored schemas must survive words becoming invalid after an analysis update.
// This policy applies only while compiling the shared stop-word sets.
enum class InvalidStopWords { REJECT, WARN_AND_DROP };

// What a filter that ends a chain makes of the terms of the chain before it.
// A text variant with such a chain can answer queries on a representation
// that has the chain without the filter (see QueryBuilder::derivedVariant),
// so a filter declares only what holds for every input.
struct DerivedTerms {
  enum class Kind : uint8_t {
    NONE,
    // Every source term gives each of its leading minGram to maxGram code
    // points as a term (fewer when it is shorter), and every emitted term with
    // a length in that range is such a prefix. A byte outside a well-formed
    // UTF-8 sequence counts as one code point. 1 <= minGram <= maxGram.
    PREFIXES,
    // Source terms at adjacent positions of one value give the term
    // first + separator + second, and every emitted term joins two or more
    // source terms or fillers in this way. No single source term is emitted.
    PAIRS,
  };
  Kind kind = Kind::NONE;
  int32_t minGram = 0;
  int32_t maxGram = 0;
  std::string separator;
  std::string filler;  // PAIRS: stands in for a position without a term; empty when nothing does
};

class TokenFilterFactory : public TokenStreamFactory {
public:
  DerivedTerms derived;
  // True when normalizeTerm applies this filter's transformation. Only these
  // filters may appear in STRING normalizers; stemmers are analysis-only.
  bool normalizing = false;
  // Once at compile time, before freezing the factory. The prefix is unfused
  // and contains only preceding stages; runtime chains never call this hook.
  virtual void prepare(TokenChain& preceding, InvalidStopWords invalidStopWords) {
    unused(preceding);
    unused(invalidStopWords);
  }
  virtual std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const = 0;
};

// The component registry (AnalysisRegistry.h, globalAnalysisRegistry()):
// the only path from a name to a stage, so validation and construction cannot
// drift.  An unknown name, or a parameter the component does not take, throws
// std::invalid_argument with a teaching message (the valid names / the
// offending keys); Schema::fromProto adds the field name.  These wrap the
// global registry (makeCharFilterFactory is declared in CharFilter.h).
std::unique_ptr<const TokenizerFactory> makeTokenizerFactory(const api::AnalyzerComponent& def);
std::unique_ptr<TokenFilterFactory> makeTokenFilterFactory(const api::AnalyzerComponent& def);


class TokenChain {
public:
  struct CharStage {
    std::unique_ptr<CharFilter> filter;
    bool normalizing;
  };
private:
  std::vector<CharStage> charStages;
  Tokenizer &head;                   // owned via `tail` (the head is the bottom of the chain)
public:
  std::unique_ptr<TokenStream> tail; // the top of the chain; pull from here
  bool stateful;                     // true iff any stage buffers state across tokens/values
  const bool tokenLocal;             // all stages opt in and the chain has no char filters

  TokenChain(Tokenizer &head, std::unique_ptr<TokenStream> tail, bool stateful = false,
             std::vector<CharStage> cleanups = {}, bool tokenLocal = false);

  TokenChain(const TokenChain&) = delete;
  TokenChain& operator=(const TokenChain&) = delete;
  TokenChain(TokenChain&&) = delete;
  TokenChain& operator=(TokenChain&&) = delete;

  // Keep unconfigured indexing on the existing borrowed-input fast path.
  void setValue(std::string_view value) {
    if (charStages.empty()) head.setValue(value);
    else setFilteredValue(value);
  }

  // Begin analysis of a fresh value (the value itself is supplied via
  // setValue). For the common stateless chain this is a single predictable
  // branch with no virtual dispatch; only a chain that contains a stateful
  // filter pays the source-ward reset() walk.
  void reset() {
    if (stateful) tail->reset();
  }

  // Whether the tokenizer finds a word in a value, also one that a filter drops.
  bool hasWord(std::string_view value) {
    setValue(value);
    reset();
    return head.incrementToken();
  }

  // Read once after incrementToken() returns false, before the next value.
  // Chains without stop filters keep this at zero, with no per-token work.
  int end() { return head.getToken().finalPositionIncrement; }

  // Normalize a single term the way this chain folds token text, without
  // segmentation - the multiterm entry point (see TokenStream::normalizeTerm).
  // Like setValue(), this invalidates the current value's buffers and offset maps.
  void normalizeTerm(std::string& term) {
    if (!charStages.empty()) normalizeCharFilters(term);
    tail->normalizeTerm(term);
  }

  Token& getToken() { return head.getToken(); }
  bool hasCharFilters() const noexcept { return !charStages.empty(); }
  // Token ends exclude trailing deletions; this is not the source value's length.
  int sourceOffset(int offset, bool isEnd);

private:
  void normalizeCharFilters(std::string& term);
  void setFilteredValue(std::string_view value);
};


// The compiled analysis plan for one effective AnalyzerDef (Lucene's Analyzer):
// immutable and thread-safe. Named presets without overrides are shared by
// the frozen registry. Schemas share inline analyzers per authored definition.
// compile() runs the component registry, so an Analyzer only exists for a
// fully validated definition and owns everything it needs (the authored
// views may be freed right after); createChain() instantiates a fresh
// non-thread-safe chain from it.
// TODO: index vs query time analyzers (getIndexingChain/getQueryingChain?)
class Analyzer {
public:
  // Canonical effective component names and parameters, before execution fusion.
  const std::string canonical;
  // Read-only by construction: only compile() creates a plan, so the derived
  // state below is always consistent with the components.
  const std::unique_ptr<const TokenizerFactory> tokenizer;
  const std::vector<std::unique_ptr<const TokenFilterFactory>> filters;
  const std::vector<std::unique_ptr<const CharFilterFactory>> charFilters;
  // The registered analyzer name this plan was expanded from, or empty when
  // authored directly. `canonical` always holds the expanded definition.
  const std::string presetName;
  // unicode_word + nfkc_cf (the common default) fuses into one StandardTokenizer
  // stage - segmentation and NFKC_CF in a single pass, remaining filters on top.
  // Equivalent output (see AnalysisTest); decided here, on validated components.
  const bool fusedHead;
  // ... and a `fold` right after nfkc_cf fuses into it as well: the fused
  // tokenizer folds only its non-ASCII tokens, skipping a filter hop and a
  // per-token scan on everything else.
  const bool fusedFold;
  // unicode_word + lowercase fuses the same way: ASCII lowercases in one bulk
  // pass, and only non-ASCII tokens pay for Unicode lowercase.
  const bool fusedLowercase;
  const bool stateful;  // some stage buffers state across tokens: chains reset() per value
  const bool tokenLocal;  // all stages opt in and the chain has no char filters
  // No stage puts two tokens at one position (each is tokenLocal). Char filters
  // do not matter here.
  const bool onePerPosition;
  // `canonical` of this chain without its last filter, when that filter
  // declares DerivedTerms; empty otherwise.
  const std::string baseCanonical;

  // Null unless the last filter declares DerivedTerms.
  const DerivedTerms* derived() const { return baseCanonical.empty() ? nullptr : &filters.back()->derived; }

  // An absent tokenizer means "whitespace".  Throws std::invalid_argument with a
  // teaching message for an unknown or unnamed component or a parameter it
  // does not take.
  // A def with `name` set expands that registered analyzer; it may carry
  // char_filters, which replace the preset's, but no tokenizer or filters.
  // Components resolve through the global registry (globalAnalysisRegistry()).
  static std::shared_ptr<const Analyzer> compile(const api::AnalyzerDef& def,
      InvalidStopWords invalidStopWords = InvalidStopWords::REJECT);
  // Same, against an explicit registry (tests).
  static std::shared_ptr<const Analyzer> compile(const api::AnalyzerDef& def, const AnalysisRegistry& registry,
      InvalidStopWords invalidStopWords = InvalidStopWords::REJECT);

  // Conservative definition equality within one registry, not behavioral equivalence.
  bool sameDefinitionAs(const Analyzer& other) const {
    return this == &other || canonical == other.canonical;
  }

  std::unique_ptr<TokenChain> createChain() const;

private:
  Analyzer(std::unique_ptr<const TokenizerFactory> tok,
           std::vector<std::unique_ptr<const TokenFilterFactory>> fs,
           std::vector<std::unique_ptr<const CharFilterFactory>> cs, std::string canonical,
           std::string presetName, std::string baseCanonical);
};

} // end namespace
