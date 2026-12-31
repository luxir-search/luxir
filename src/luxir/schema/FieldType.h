// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/analysis/Analyzer.h"
#include "luxir/codec/VectorCodec.h"
#include "luxir/reader/Postings.h"
#include "luxir/search/Similarity.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/StrRef.h"
#include "luxir/value/ValueTypes.h"

#include <cassert>
#include <cstdint>
#include <memory>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace luxir {

namespace api { struct Val; }  // the wire value oneof (api/luxir_types.hpp)

// Request/update-scoped inputs that can affect value coercion. Updates use the
// default UTC frame; request-facing parser seams always pass the whole context.
struct CoerceContext {
  std::optional<int64_t> dateMathNowEpochMillis;
  TimeZone timeZone = TimeZone::utc();
  // Omitted means the field's unit. Request modes may supply a different unit.
  std::optional<DateUnit> dateInputUnit = std::nullopt;
  bool decimalScaled = false;
};



// FieldType contains meta-data about a field, including all the information necessary
// to index that field.  It is independent of any given index segment, as it must exist
// before indexing any data.
class FieldType {
public:
  // Ingest only: a zero-length string counts as no value. Set from the schema's
  // coerce option on INT, FLOAT, DOUBLE and DECIMAL fields; query parsing still
  // rejects it.
  bool emptyStringIsMissing = false;

  // Field records persist these ordinals. Append new types and update LAST_TYPE.
  enum Type {
    NONE=0,
    STRING,   // unanalyzed string field
    TEXT,     // analyzed text field (if indexed)
    BIN,      // binary field
    INT,
    FLOAT,
    DOUBLE,
    ID,       // unique id field
    VECTOR,   // dense float vector; column-stored as fixed-size bytes
    DATE,     // timestamp; column-stored as int64 epoch units (default ms)
    GEO_POINT, // latitude/longitude point; packed into one int64 column value
    BOOLEAN,  // true/false; column-stored as 0/1
    DECIMAL,  // fixed-point number; scale in type flags
    IP,       // 16-byte address term
    NESTED,   // structural row-space declaration, never a physical field
    // [min, max] interval (RangeFieldType); the column holds two encoded
    // int64 values per document, min then max.
    INTERVAL,
    SPARSE_VECTOR, // f16-in-freq postings
    LAST_TYPE = SPARSE_VECTOR
  };

  enum class Storage { NONE, TERMS, TEXT, BIN, INT64, VECTOR };

  static constexpr Storage storage(Type type) {
    switch (type) {
      case NONE: case NESTED: return Storage::NONE;
      case STRING: case ID: case IP: return Storage::TERMS;
      case TEXT: case SPARSE_VECTOR: return Storage::TEXT;
      case BIN: return Storage::BIN;
      case INT: case FLOAT: case DOUBLE: case DATE: case GEO_POINT: case BOOLEAN: case DECIMAL: case INTERVAL: return Storage::INT64;
      case VECTOR: return Storage::VECTOR;
    }
    throw std::invalid_argument("Unknown field storage type");
  }

  // Ordered scalar values in the shared int64 column: numeric queries,
  // field sorts and one-dimensional points all use this storage family.
  static constexpr bool isNumericColumn(Type type) {
    return storage(type) == Storage::INT64 && type != GEO_POINT && type != INTERVAL;
  }

  // Every type in the shared int64 column, also geo points and intervals:
  // the column layout is the same, only the meaning of each value differs.
  static constexpr bool isInt64Column(Type type) { return storage(type) == Storage::INT64; }

  static constexpr uint32_t DICTIONARY_BOUNDS_CAP = 32;

  static constexpr uint32_t dictionaryBoundsCap(Type type) noexcept {
    return type == ID ? PackedTerm::MAX_LEN : DICTIONARY_BOUNDS_CAP;
  }

  static constexpr bool usesGeoPoints(Type type) { return type == GEO_POINT; }

  static std::string_view typeName(Type type);
  // Decode parameters using the persisted type, independently of any schema.
  // Unknown types and bits are invalid. DATE defines its unit in bit 0.
  static constexpr bool hasTypeParameters(Type type) noexcept {
    return type == DECIMAL || type == DATE || type == INTERVAL;
  }
  static uint32_t typeParameters(Type type, uint32_t parameters);
  static const char* typeParametersError(Type type, uint32_t parameters) noexcept;
  static std::string describeType(Type type, uint32_t parameters);
  using SignatureProps = std::map<std::string, std::string>;
  virtual void signatureProps(SignatureProps& out) const;

  enum Capability : uint32_t {
    MATCH = 1u << 0, ANY_OF = 1u << 1, PREFIX = 1u << 2,
    PATTERN = 1u << 3, FUZZY = 1u << 4, FREE_TEXT = 1u << 5,
    TERM_FILTER = 1u << 6, RANGE = 1u << 7, SORT = 1u << 8,
    FIELD_FACET = 1u << 9, RANGE_FACET = 1u << 10,
    COLLAPSE = 1u << 11, VALUE_EXPR = 1u << 12, RANGE_RELATION = 1u << 13
  };

  // Type support only; callers validate indexing and column configuration.
  virtual uint32_t capabilities() const;
  virtual std::string_view capabilityRemedy(uint32_t required) const { return {}; }
  // The schema type name in errors; a class sharing a physical type can differ.
  virtual std::string_view typeLabel() const { return typeName(type_); }
  bool supports(uint32_t required) const { return (capabilities() & required) == required; }
  // `operation` names what needs the capability, or makes the name for an error.
  template <typename Operation>
  void requireCapability(uint32_t required, const Operation& operation, std::string_view fieldName) const {
    if (supports(required)) return;
    if constexpr (std::is_invocable_v<const Operation&>) lacksCapability(required, operation(), fieldName);
    else lacksCapability(required, operation, fieldName);
  }
  [[noreturn]] void lacksCapability(uint32_t required, std::string_view operation,
                                    std::string_view fieldName) const;

  // Physical projection available to index sorting under this configuration.
  enum class KeyProjection { NONE, NUMBER, TERM, HILBERT };
  virtual KeyProjection keyProjection() const {
    return hasColumn() && storage(type_) == Storage::INT64 && supports(SORT)
        ? KeyProjection::NUMBER : KeyProjection::NONE;
  }

  using flag_type = int32_t;

  // Persisted schema flags. The low seven bits fit in one byte on disk.
  static constexpr flag_type INDEX_DOCS = (1 << 0);
  static constexpr flag_type INDEX_DOCS_FREQS = INDEX_DOCS | (1 << 1);
  static constexpr flag_type INDEX_DOCS_FREQS_POSITIONS = INDEX_DOCS_FREQS | (1 << 2);
  static constexpr flag_type COLUMN_STORED = (1 << 3);  // Values are stored in a columnar format.
  static constexpr flag_type MULTI_VALUED = (1 << 4);   // A document can have several values.
  static constexpr flag_type STORED = (1 << 5);  // Raw values are kept in the stored-fields resource.
  // RANGE query contract. Numeric fields use a 1-D points index; GEO_POINT and
  // the range types use a 2-D BKD index.
  static constexpr flag_type INDEX_RANGE = (1 << 6);
  // Multi-valued set is the default; arrays retain source order and repeats.
  // A physical property of the segment, not a format marker.
  static constexpr flag_type MULTI_ARRAY = (1 << 7);
  static constexpr flag_type NUM_TOKENS_APPROX = (1 << 8);
  static constexpr flag_type NUM_TOKENS_EXACT = (1 << 9);
  // TEXT storage: no per-doc length norms. Fields without freqs never carry norms.
  static constexpr flag_type OMIT_NORMS = (1 << 10);

  // Schema-only roles.
  static constexpr flag_type ABSTRACT = (1 << 29);  // Usable via suffix matching or inheritance.
  static constexpr flag_type DERIVED = (1 << 30);   // Named representation of a logical field.
  // A plugin field type's output: its values come from the type's split of
  // the submitted value, not the value itself (see FieldTypeRegistry.h).
  static constexpr flag_type PLUGIN_OUTPUT = (1 << 25);
  // An output addressable by its exact name only: no patterns or catalogs.
  static constexpr flag_type OUTPUT_EXPLICIT = (1 << 26);
  // An output only its type reaches: a request naming it gets the error of an
  // unknown name, and it is in no pattern or catalog.
  static constexpr flag_type OUTPUT_PRIVATE = (1 << 27);
  // An output whose values a request cannot retrieve by name.
  static constexpr flag_type NOT_RETRIEVABLE = (1 << 28);

  static constexpr flag_type SCHEMA_ROLES = ABSTRACT | DERIVED | PLUGIN_OUTPUT | OUTPUT_EXPLICIT
      | OUTPUT_PRIVATE | NOT_RETRIEVABLE;
  // Every recognized flag, including the roles that stay in the schema.
  static constexpr flag_type KNOWN_FLAGS = [] {
    constexpr flag_type bits[] = {
      INDEX_DOCS, INDEX_DOCS_FREQS ^ INDEX_DOCS,
      INDEX_DOCS_FREQS_POSITIONS ^ INDEX_DOCS_FREQS,
      COLUMN_STORED, MULTI_VALUED, STORED, INDEX_RANGE, MULTI_ARRAY,
      NUM_TOKENS_APPROX, NUM_TOKENS_EXACT, OMIT_NORMS
    };
    flag_type used = SCHEMA_ROLES;
    for (auto bit : bits) {
      if (bit == 0 || (bit & (bit - 1)) != 0 || (used & bit) != 0) throw "Field flags must use distinct single bits";
      used |= bit;
    }
    return used;
  }();

  const FieldType::Type type_;
  const std::string name_;
  flag_type flags_;
  // String and bytes arms already contain term bytes, before normalization or fitting.
  const bool rawTextTerms;
  // Determines indexed and query term bytes.
  TermPolicy longTerms = TermPolicy::HASH128;
  // BM25 scoring parameters; read at query time, so changes need no reindex.
  Bm25Params bm25;
  // When STORED is set, raw values are routed to the stored-fields resource
  // with this name (default: Postings::STORED_DEFAULT_RESOURCE).  Shared by
  // TEXT, STRING, and ID.  Ignored by field types that don't support STORED.
  std::string storedResource_ = std::string(Postings::STORED_DEFAULT_RESOURCE);
  // Keep a stored copy even when the document's source holds the value.
  bool storedCopy_ = true;

  // constructor
  FieldType(std::string_view name, FieldType::Type type, int flags, bool rawTextTerms = false) :
     type_(type), name_(name), flags_(flags), rawTextTerms(rawTextTerms) {
    if ((flags_ & MULTI_VALUED) && arrayOnly(type)) flags_ |= MULTI_ARRAY;
  }

  bool isSet(flag_type flag) {
    return (flags_ & flag);
  }
  bool notSet(flag_type flag) {
    return !(flags_ & flag);
  }

  virtual ~FieldType() = default;

  // Return the basic type of the field.
  FieldType::Type type() const { return type_; }


  // The name of the field type (which is not necessarily the name of the field)
  std::string_view name() { return name_; }

  bool isAbstract() { return (bool) (flags_ & ABSTRACT); }
  bool isDerived() const { return (bool) (flags_ & DERIVED); }
  bool isPluginOutput() const { return (bool) (flags_ & PLUGIN_OUTPUT); }
  // Left out of patterns and catalogs: an explicit or private output.
  bool hiddenOutput() const { return (bool) (flags_ & (OUTPUT_EXPLICIT | OUTPUT_PRIVATE)); }

  // Segment flags record the schema's indexing and value semantics. End ranks
  // are optional for singleton columns.
  flag_type segmentFlags() const {
    flag_type flags = flags_ & ~SCHEMA_ROLES;
    // Intervals are logically single-valued; their endpoint column is a pair array.
    if (type_ == INTERVAL) flags |= MULTI_VALUED | MULTI_ARRAY;
    return flags;
  }
  virtual uint32_t segmentTypeParameters() const { return 0; }

  // TODO: check standard on cast of int to bool (check generated code too)
  bool indexed() const { return (bool) (flags_ & INDEX_DOCS); }

  bool rangeIndexed() const { return (bool) (flags_ & INDEX_RANGE); }

  // The index level is cumulative: DOCS < DOCS_FREQS < DOCS_FREQS_POSITIONS.
  // A level is present only when all of that level's bits are set; a plain
  // bit-and would report a DOCS-only field as having freqs/positions.
  static bool hasFreqs(flag_type flags) { return (flags & INDEX_DOCS_FREQS) == INDEX_DOCS_FREQS; }
  static bool hasPositions(flag_type flags) { return (flags & INDEX_DOCS_FREQS_POSITIONS) == INDEX_DOCS_FREQS_POSITIONS; }
  // Length norms (and the block impacts built from them) for TEXT postings.
  static bool hasNorms(Type type, flag_type flags) {
    return type == TEXT && hasFreqs(flags) && !(flags & OMIT_NORMS);
  }

  bool hasFreqs() { return hasFreqs(flags_); }

  bool hasPositions() { return hasPositions(flags_); }

  bool hasNorms() const { return hasNorms(type_, flags_); }
  bool hasStoredPhraseSource() const {
    return isStored() && (type_ == TEXT || type_ == STRING || type_ == ID);
  }

  bool multiValued() { return (bool) (flags_ & MULTI_VALUED); }
  bool multiArray() const { return (flags_ & MULTI_ARRAY) != 0; }
  bool multiSet() const { return (flags_ & MULTI_VALUED) && !multiArray(); }
  static bool arrayOnly(Type type) { return type == TEXT || type == VECTOR || type == GEO_POINT; }

  bool hasColumn() const { return (bool) (flags_ & COLUMN_STORED); }

  bool isStored() const { return (bool) (flags_ & STORED); }

  // ---- Val -> field-native coercion ----
  // One contract shared by ingest and query build so both sides coerce
  // identically (a doc ingested via one rule must be findable by querying the
  // same literal).  Concrete field types override the primitive matching
  // their native storage; the defaults throw.  The shared conversion core and
  // the rules live in schema/ValCoerce.h; definitions are in ValCoerce.cpp so
  // this widely-included header stays independent of the api types.

  // The encoded int64 the standard int column stores for this field type:
  // the raw integer for INT, sortable bits for FLOAT/DOUBLE (NumericUtils),
  // epoch units for DATE (ISO-8601 strings parsed on the way in). Throws on
  // impossible values (per-doc failure at ingest, request error at query
  // build).
  // context fixes NOW for the surrounding request/update. Other numeric types
  // ignore it; a missing value lets DATE capture the clock at this call.
  virtual int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const;

  // Integer-lattice gaps and origins, which must not use literal rounding.
  virtual __int128 coerceGridValue(const api::Val& val, std::string_view fieldName,
      std::string_view role, const CoerceContext& context) const;

  // Fallback for point types without a cheaper non-throwing coercer.
  virtual std::optional<int64_t> tryCoerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const;

  virtual ValueNature valueNature() const { return ValueNature::NUMBER; }

  enum class LiteralUse : uint8_t { MATCH, MEMBER, GTE, GT, LTE, LT };
  struct IntWindow {
    int64_t lo = INT64_MIN, hi = INT64_MAX;
    bool granuleSkipped = false;
    bool unroundedNow = false;
    bool empty() const { return lo > hi; }
  };

  // Inclusive encoded values admitted by a query literal. MEMBER returns a
  // point or empty; bounds return half-lines. Ingest still uses coerceColInt64.
  virtual IntWindow coerceIntWindow(
      const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const;

  // Only invalid_value is an uncoercible literal; other errors still throw.
  virtual std::optional<IntWindow> tryCoerceIntWindow(
      const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const;

  struct TermWindow {
    std::string_view lo, hi;
    bool point() const { return lo == hi; }
  };
  virtual TermWindow coerceTermWindow(const api::Val& val, std::string_view fieldName,
      std::span<char> buf) const;
  virtual std::optional<TermWindow> tryCoerceTermWindow(const api::Val& val,
      std::string_view fieldName, std::span<char> buf) const;

  // Term/text bytes for term-backed fields (TEXT/STRING/ID).  Numeric and
  // bool arms render canonically into buf (>= coerce::TEXT_BUF_SIZE bytes)
  // and return a view of it; string/bytes arms pass through as views of the
  // original value.  Callers must consume the result before buf is reused.
  virtual std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
                                      std::span<char> buf) const;
};


class NestedFieldType final : public FieldType {
public:
  bool reverseMap;

  explicit NestedFieldType(std::string_view name, bool reverseMap = true)
      : FieldType(name, NESTED, 0), reverseMap(reverseMap) {}
};

class TextFieldType : public FieldType {
public:
  // The compiled plan (analysis/Analyzer.h), shared by fields inheriting the same
  // authored definition; equal inline definitions may have separate plans.
  std::shared_ptr<const Analyzer> analyzer_;
  bool storedPhrases = false;
  // Whether the field can tell a phrase from its words.
  bool matchesPhrases() { return hasPositions() || storedPhrases; }
  bool offsets = true;  // Record position checkpoints beside stored text.
  bool endpos = false;  // Store exclusive value ends.

  // Positions jump by this between values of a multi-valued text field. The
  // gap discourages ordinary phrase matches but does not isolate values:
  // slop >= 100 can cross the boundary (adjacent raw positions differ by 101).
  static constexpr int POSITION_INCREMENT_GAP = TextPosition::GAP;

  TextFieldType(std::string_view name, int flags, std::shared_ptr<const Analyzer> analyzer)
    : FieldType(name, FieldType::TEXT, flags, true), analyzer_(std::move(analyzer)) {}

  // Parameterless components by name (tests, benches, hand-built schemas);
  // throws like Analyzer::compile.  Defined in FieldType.cpp so this header
  // stays independent of the api types.
  TextFieldType(std::string_view name, int flags = INDEX_DOCS_FREQS_POSITIONS,
                std::string_view tokenizer = "whitespace", std::vector<std::string> filters = {});
  void signatureProps(SignatureProps& out) const override;
  uint64_t analysisFingerprint() const {
    return indexed() && !isPluginOutput() ? analyzer_->fingerprint(longTerms) : 0;
  }
  bool matchesAnalysisFingerprint(uint64_t fingerprint) const {
    return fingerprint && fingerprint == analysisFingerprint();
  }

  // Whether a text has the same terms in a field of the other type.
  bool analyzesLike(const TextFieldType& other) const {
    return analyzer_->sameDefinitionAs(*other.analyzer_) && longTerms == other.longTerms;
  }

  std::string_view capabilityRemedy(uint32_t required) const override {
    return (required & (SORT | VALUE_EXPR | COLLAPSE | RANGE_FACET)) ? "use a string variant" : "";
  }

  // Create a new non-thread-safe analyzer chain for this text field type
  std::unique_ptr<TokenChain> createAnalyzer(std::string_view fieldName) {
    unused(fieldName);
    return analyzer_->createChain();
  }

  std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
                              std::span<char> buf) const override;
};

class StrFieldType : public FieldType {
public:
  std::shared_ptr<const Analyzer> normalizer;
  // Set only by FlattenedFieldType; see flattenedType().
  const bool flattened = false;

  KeyProjection keyProjection() const override {
    return hasColumn() && (segmentFlags() & INDEX_DOCS) ? KeyProjection::TERM : KeyProjection::NONE;
  }

  StrFieldType(std::string_view name, int flags=INDEX_DOCS | COLUMN_STORED,
               std::shared_ptr<const Analyzer> normalizer = {})
    : FieldType(name, FieldType::STRING, flags, true), normalizer(std::move(normalizer)) {}
  void signatureProps(SignatureProps& out) const override;

  // Whether a value is the same term in a field of the other type, apart from its
  // length limit.
  bool normalizesLike(const StrFieldType& other) const {
    if (!normalizer || !other.normalizer) return normalizer == other.normalizer;
    return normalizer->sameDefinitionAs(*other.normalizer);
  }

  // Hot paths (ingest and query literals) must retain a chain from normalizer->createChain().
  void normalize(std::string& value) const;

  std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
                              std::span<char> buf) const override;

protected:
  StrFieldType(std::string_view name, int flags, bool flattened)
    : FieldType(name, FieldType::STRING, flags, true), flattened(flattened) {}
};

// The FLATTENED schema class. Each value is a JSON object whose leaves are
// indexed into this one multi-valued STRING field (schema/Flattened.h):
//
//   "<key path>\0<leaf>"   one per leaf, the key path joining keys with '.'
//   "\0<leaf>"             the same leaf without its key (bare-value terms)
//
// Segments record a plain STRING with an ord column, so writers, merges and
// readers are unchanged and the index format does not move. A query or facet
// on "field.key.path" resolves to the root with that path's term prefix
// (ResolvedFieldHandle::flatPrefix), so only term-dictionary operations apply.
class FlattenedFieldType final : public StrFieldType {
public:
  static constexpr int32_t DEFAULT_DEPTH_LIMIT = 20;
  // Ingest-time options: kept out of the signature, since changing them does
  // not change what existing segments hold.
  int32_t depthLimit;
  int32_t ignoreAbove;  // leaves longer than this are not indexed; 0 = no limit

  FlattenedFieldType(std::string_view name, int flags, int32_t depthLimit = DEFAULT_DEPTH_LIMIT,
                     int32_t ignoreAbove = 0)
    : StrFieldType(name, flags, true), depthLimit(depthLimit), ignoreAbove(ignoreAbove) {}

  void signatureProps(SignatureProps& out) const override;
  // Term-dictionary operations only: values have no per-key column, and an
  // automaton would have to skip the key path inside each term.
  uint32_t capabilities() const override {
    return MATCH | ANY_OF | PREFIX | RANGE | FIELD_FACET | TERM_FILTER;
  }
  std::string_view capabilityRemedy(uint32_t) const override {
    return "flattened fields support match, any_of, prefix, range and exists queries and field facets";
  }
  std::string_view typeLabel() const override { return "flattened"; }
  // Terms mix key paths, so no term orders a document.
  KeyProjection keyProjection() const override { return KeyProjection::NONE; }
};

// The field as a FLATTENED field, or null.
inline const FlattenedFieldType* flattenedType(const FieldType* type) {
  if (type == nullptr || type->type_ != FieldType::STRING) return nullptr;
  return static_cast<const StrFieldType*>(type)->flattened ? static_cast<const FlattenedFieldType*>(type) : nullptr;
}

class IpFieldType : public FieldType {
public:
  IpFieldType(std::string_view name, int flags=INDEX_DOCS | COLUMN_STORED)
    : FieldType(name, FieldType::IP, flags) {}
  ValueNature valueNature() const override { return ValueNature::IP; }
  uint32_t capabilities() const override {
    return FieldType::capabilities() & ~(PREFIX | PATTERN | FUZZY | FREE_TEXT | TERM_FILTER);
  }
  std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
      std::span<char> buf) const override;
  TermWindow coerceTermWindow(const api::Val& val, std::string_view fieldName,
      std::span<char> buf) const override;
  std::optional<TermWindow> tryCoerceTermWindow(const api::Val& val,
      std::string_view fieldName, std::span<char> buf) const override;
};

class IntFieldType : public FieldType {
public:
  IntFieldType(std::string_view name, int flags=COLUMN_STORED) : FieldType(name, FieldType::INT, flags) {
  }

  IntWindow coerceIntWindow(const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
  std::optional<IntWindow> tryCoerceIntWindow(const api::Val& val, LiteralUse use,
      std::string_view fieldName, const CoerceContext& context = {}) const override;

  int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;

  std::optional<int64_t> tryCoerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
};

class ValueEndsFieldType final : public IntFieldType {
public:
  const std::string sourceLabel;

  ValueEndsFieldType(std::string_view name, flag_type flags, std::string_view source)
      : IntFieldType(name, flags), sourceLabel(source) {}
  KeyProjection keyProjection() const override { return KeyProjection::NONE; }
  void signatureProps(SignatureProps& out) const override;
};

class DecimalFieldType : public FieldType {
public:
  static constexpr int MAX_SCALE = 18;
  int scale;

  DecimalFieldType(std::string_view name, int scale, int flags=COLUMN_STORED)
    : FieldType(name, FieldType::DECIMAL, flags), scale(scale) { typeParameters(DECIMAL, scale); }

  ValueNature valueNature() const override { return decimalValueNature(scale); }
  uint32_t segmentTypeParameters() const override { return scale; }
  void signatureProps(SignatureProps& out) const override;
  int64_t coerceColInt64(const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
  IntWindow coerceIntWindow(const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
  std::optional<IntWindow> tryCoerceIntWindow(const api::Val& val, LiteralUse use,
      std::string_view fieldName, const CoerceContext& context = {}) const override;
  __int128 coerceGridValue(const api::Val& val, std::string_view fieldName,
      std::string_view role, const CoerceContext& context) const override;
};

// BOOLEAN stores 0 (false) or 1 (true) in the standard int column.
class BoolFieldType : public FieldType {
public:
  BoolFieldType(std::string_view name, int flags=COLUMN_STORED)
    : FieldType(name, FieldType::BOOLEAN, flags) {}

  ValueNature valueNature() const override { return ValueNature::BOOLEAN; }
  uint32_t capabilities() const override { return FieldType::capabilities() & ~RANGE_FACET; }

  int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
  std::optional<int64_t> tryCoerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
};

// FLOAT and DOUBLE fields store Lucene-style sortable bits in the standard
// int column (see util/NumericUtils.h): the encoded int64 orders the same as
// the floating point value, so sorting and min/max work on the column
// directly; consumers that need the numeric value decode at the edges.
class FloatFieldType : public FieldType {
public:
  FloatFieldType(std::string_view name, int flags=COLUMN_STORED) : FieldType(name, FieldType::FLOAT, flags) {
  }

  uint32_t capabilities() const override { return FieldType::capabilities() & ~COLLAPSE; }

  int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;

  std::optional<int64_t> tryCoerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
};

class DoubleFieldType : public FieldType {
public:
  DoubleFieldType(std::string_view name, int flags=COLUMN_STORED) : FieldType(name, FieldType::DOUBLE, flags) {
  }

  uint32_t capabilities() const override { return FieldType::capabilities() & ~COLLAPSE; }

  int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;

  std::optional<int64_t> tryCoerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
};

// DATE stores int64 epoch units directly in the standard int column. Signed
// counts sort chronologically without a transform. Numeric ingest uses the
// field's unit; ISO text is converted from milliseconds plus a sub-ms remainder.
//
// A local date (schema type LOCAL_DATE) is a calendar date with no time of
// day: a birthday or an invoice date.  It stores the same int64 epoch millis
// of UTC midnight in the same column, so segments, sorting, merging and
// output are DATE's, and the segment records FieldType::DATE.  What differs
// is the civil frame: ingest accepts only values at UTC midnight, and query
// literals, date math and calendar range facets resolve in UTC whatever the
// request or facet time_zone, so a date never shifts into a neighbouring day.
class DateFieldType : public FieldType {
public:
  DateUnit unit;
  const bool local;

  DateFieldType(std::string_view name, int flags=COLUMN_STORED, DateUnit unit=DateUnit::MILLIS,
                bool local=false)
    : FieldType(name, FieldType::DATE, flags), unit(unit), local(local) {
    typeParametersForUnit(unit);
    assert(!local || unit == DateUnit::MILLIS);
  }

  // Whether `fieldType` is a DATE field with calendar-date semantics.
  static bool isLocal(FieldType& fieldType) {
    return fieldType.type() == FieldType::DATE && ((DateFieldType&)fieldType).local;
  }

  // The civil frame this field resolves literals in: UTC for a local date,
  // the request's zone otherwise.
  CoerceContext frame(const CoerceContext& context) const {
    if (!local) return context;
    CoerceContext utc = context;
    utc.timeZone = TimeZone::utc();
    return utc;
  }

  static uint32_t typeParametersForUnit(DateUnit unit);
  static DateUnit unitFromTypeParameters(uint32_t parameters);
  // The unit of a field type whose type() is DATE.
  static DateUnit unitOf(const FieldType& type) { return ((const DateFieldType&)type).unit; }
  ValueNature valueNature() const override { return dateValueNature(unit); }
  void signatureProps(SignatureProps& out) const override;
  uint32_t segmentTypeParameters() const override { return typeParametersForUnit(unit); }
  __int128 coerceGridValue(const api::Val& val, std::string_view fieldName,
      std::string_view role, const CoerceContext& context) const override;

  int64_t coerceColInt64(
      const api::Val& val, std::string_view fieldName,
      const CoerceContext& context = {}) const override;

  IntWindow coerceIntWindow(
      const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const override;

  std::optional<IntWindow> tryCoerceIntWindow(
      const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
};

class GeoPointFieldType : public FieldType {
public:
  // Skip a value that is not a valid point instead of failing the document.
  bool ignoreMalformed;
  // Accept a third (z, altitude) coordinate and drop it; otherwise reject it.
  bool ignoreZValue;

  KeyProjection keyProjection() const override { return hasColumn() ? KeyProjection::HILBERT : KeyProjection::NONE; }

  GeoPointFieldType(std::string_view name, int flags=COLUMN_STORED,
                    bool ignoreMalformed = false, bool ignoreZValue = true)
    : FieldType(name, FieldType::GEO_POINT, flags),
      ignoreMalformed(ignoreMalformed), ignoreZValue(ignoreZValue) {
  }

  ValueNature valueNature() const override { return ValueNature::GEO_POINT; }
  uint32_t capabilities() const override { return VALUE_EXPR; }
};

// An interval of INT, DOUBLE or DATE endpoints. Each endpoint is stored with
// its element type's column encoding (raw int64, sortable double bits, epoch
// millis), so encoded order is value order and both [min, max] and query
// bounds compare as plain int64. Open double ends store encoded infinities;
// open long and date ends store the int64 extremes.
//
// The segment column is laid out like a multi-valued int column with two
// values per document (min, max), so merges, deletes and the column scans
// reuse that machinery. INDEX_RANGE adds a 2-D points index over (min, max)
// (BasicBKDWriter<BKDInt64Traits>).
class RangeFieldType : public FieldType {
public:
  static constexpr uint32_t ELEMENT_PARAMETERS_SHIFT = 2;
  static constexpr uint32_t ELEMENT_KIND_MASK = (1u << ELEMENT_PARAMETERS_SHIFT) - 1;

  // INT, DOUBLE or DATE: the type each endpoint coerces and renders as.
  const std::shared_ptr<FieldType> element;

  RangeFieldType(std::string_view name, FieldType::Type elementType, int flags=COLUMN_STORED);

  static Type tryElementTypeFromParameters(uint32_t parameters) noexcept {
    switch (parameters & ELEMENT_KIND_MASK) {
      case 0: return INT;
      case 1: return DOUBLE;
      case 2: return DATE;
      default: return NONE;
    }
  }

  static Type elementTypeFromParameters(uint32_t parameters) {
    auto type = tryElementTypeFromParameters(parameters);
    if (type == NONE) throw std::runtime_error("Unknown range element kind");
    return type;
  }

  FieldType::Type elementType() const { return element->type(); }
  uint32_t capabilities() const override { return MATCH | RANGE | RANGE_RELATION; }
  // Low bits encode the element kind (long, double, date); upper bits carry
  // the element's persisted parameters.
  uint32_t segmentTypeParameters() const override {
    uint32_t kind = elementType() == DOUBLE ? 1u : elementType() == DATE ? 2u : 0u;
    return kind | (element->segmentTypeParameters() << ELEMENT_PARAMETERS_SHIFT);
  }
  void signatureProps(SignatureProps& out) const override {
    element->signatureProps(out);
    out["type"] = "\"" + std::string(typeName()) + "\"";
  }

  // The schema type name: long_range, double_range or date_range.
  std::string_view typeName() const;

  IntWindow domainBounds() const;
  IntWindow coerceIntWindow(const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context = {}) const override;
  std::optional<IntWindow> tryCoerceIntWindow(const api::Val& val, LiteralUse use,
      std::string_view fieldName, const CoerceContext& context = {}) const override;
  IntWindow coerceIngestBound(const api::Val& val, LiteralUse use, std::string_view fieldName,
      const CoerceContext& context) const;

};

class SparseVectorFieldType : public FieldType {
public:
  static constexpr flag_type FLAGS = INDEX_DOCS_FREQS | OMIT_NORMS;

  explicit SparseVectorFieldType(std::string_view name)
    : FieldType(name, SPARSE_VECTOR, FLAGS) {
    longTerms = TermPolicy::REJECT;
  }

  uint32_t capabilities() const override { return MATCH | ANY_OF; }
  std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
                            std::span<char> buf) const override;
};

// Unique id field
class IdFieldType : public FieldType {
public:
  IdFieldType(std::string_view name, int flags=INDEX_DOCS | COLUMN_STORED) : FieldType(name, FieldType::ID, flags, true) {
  }
  void signatureProps(SignatureProps& out) const override;

  std::string_view coerceTerm(const api::Val& val, std::string_view fieldName,
                              std::span<char> buf) const override;
};

// Resolved ANN overlay settings of a vector field (api::VectorAnnDef with
// defaults applied: RaBitQ unless explicitly selected otherwise). Build-time
// parameters are recorded in each overlay's VectorAuxMeta, so a change only
// affects overlays built afterwards;
// rabitqQueryBits is a search-time parameter read from the current schema.
struct VectorAnnConfig {
  enum Codec {
    RABITQ = 0,
    PQ = 1,
  };
  static constexpr int32_t DEFAULT_RABITQ_BITS = 0;
  static constexpr int32_t DEFAULT_RABITQ_QUERY_BITS = 4;
  static constexpr int32_t DEFAULT_PQ_BITS = 8;

  Codec codec = RABITQ;
  int32_t nlist = 0;  // 0 = sqrt(segment vectors), capped
  int32_t rabitqBits = DEFAULT_RABITQ_BITS;
  int32_t rabitqQueryBits = DEFAULT_RABITQ_QUERY_BITS;
  int32_t pqM = 0;    // 0 = derived from dims
  int32_t pqBits = DEFAULT_PQ_BITS;

  // A second bit narrows the estimate intervals, so fewer candidates need
  // exact rescoring; the gain shrinks as dims grow. Measured k=100 latency
  // gain of 2 bits: about 22% at 128-256 dims, 13% at 384, 9% at 512, ~1% at
  // >= 768; at k=10 none from 384 up. Build CPU is 1.5-1.8x either way.
  static constexpr int32_t RABITQ_ONE_BIT_MIN_DIMS = 384;
  int32_t resolvedRabitqBits(int32_t dims) const {
    return rabitqBits != 0 ? rabitqBits : (dims < RABITQ_ONE_BIT_MIN_DIMS ? 2 : 1);
  }
};

// Dense float vector field.  Values are stored as fixed-size byte blobs
// through the standard binary-column path (see VectorHandler).  inputDims_ may
// be 0, in which case the first indexed value in a segment fixes the segment's
// per-vector size; a positive inputDims_ enforces validation at index time.
//
// truncateDims_ > 0 keeps only the first truncateDims_ components of every
// indexed and query vector (Matryoshka embeddings).  storedDims() is the
// dimension the column, ANN overlays and kNN scoring see; inputDims() is the
// declared dimension of the full vectors clients send.
//
// metric_ controls whether the field is searchable by kNN / ANN.  NONE means
// storage-only; L2 / IP / COSINE pick the similarity metric for exact column
// scan and future aux-backed ANN engines.  HAMMING scores BIT columns by exact
// scan only.
class VectorFieldType : public FieldType {
public:
  enum Metric {
    METRIC_NONE = 0,
    METRIC_L2 = 1,
    METRIC_IP = 2,
    METRIC_COSINE = 3,
    METRIC_HAMMING = 4,
  };

  // Squared norm at or below which a cosine vector has no direction.
  static constexpr double MIN_COSINE_NORM_SQ = 1.0e-30;
  // Largest accepted element magnitude.  Squared norms stay below dims * 2^80,
  // far enough under float32 range that every distance FAISS computes while
  // training, assigning, and encoding, and every exact score, stays finite.
  static constexpr float MAX_ELEMENT_MAGNITUDE = 0x1p40f;

  int32_t inputDims_;
  int32_t truncateDims_;
  Metric metric_;
  // Caller asserts incoming vectors are unit-norm.  COSINE write and aux-build
  // paths trust the bytes as-is.  Ignored for non-COSINE metrics.
  bool normalized_;
  // COSINE fields normalize vectors before column storage by default.  Ignored
  // for non-COSINE metrics.
  bool normalizeOnWrite_;
  // Column storage encoding (f32 / f16 / bf16 / sq8 / bit).  Recorded per segment, so a
  // later schema change never reinterprets existing segments.
  VectorEncoding encoding_;
  // ANN overlay codec and parameters (schema "ann").
  VectorAnnConfig ann_;

  VectorFieldType(std::string_view name, int32_t dims = 0,
                  int flags = COLUMN_STORED,
                  Metric metric = METRIC_NONE,
                  bool normalized = false,
                  bool normalizeOnWrite = true,
                  VectorEncoding encoding = VectorEncoding::F32,
                  VectorAnnConfig ann = {},
                  int32_t truncateDims = 0)
    : FieldType(name, FieldType::VECTOR, flags),
      inputDims_(dims),
      truncateDims_(truncateDims),
      metric_(metric),
      normalized_(normalized),
      normalizeOnWrite_((metric == METRIC_COSINE) && normalizeOnWrite && !normalized),
      encoding_(encoding),
      ann_(ann) {
    assert(truncateDims == 0 || (truncateDims > 0 && truncateDims < dims));
  }

  // Stored dimension (0 = inferred per segment).
  int32_t storedDims() const { return truncateDims_ > 0 ? truncateDims_ : inputDims_; }
  void signatureProps(SignatureProps& out) const override;
  int32_t inputDims() const { return inputDims_; }
  int32_t truncateDims() const { return truncateDims_; }
  Metric metric() const { return metric_; }
  bool normalized() const { return normalized_; }
  bool normalizeOnWrite() const { return normalizeOnWrite_; }
  // Whether segments written under this type get unit vectors: cosine with
  // write-time normalization or caller-asserted unit input.  A segment records
  // what it got on its column (VectorReader::writtenUnit); readers and merges
  // never take it from here.
  bool writesUnitVectors() const { return metric_ == METRIC_COSINE && (normalized_ || normalizeOnWrite_); }
  VectorEncoding encoding() const { return encoding_; }
  const VectorAnnConfig& ann() const { return ann_; }

  // The contract for every indexed and query vector: inputDims() components
  // (or truncateDims() for an already truncated vector), all finite with
  // magnitude at most MAX_ELEMENT_MAGNITUDE.  Returns
  // the error text, or empty when vec is valid.  A valid vec is stored and
  // searched as its first storedSize(vec.size()) components.
  std::string inputError(std::span<const float> vec) const;
  size_t storedSize(size_t n) const { return truncateDims_ > 0 ? (size_t)truncateDims_ : n; }

  // True iff this field supports kNN / ANN search.  Exact flat search can run
  // directly over the column; real ANN engines may also build aux artifacts.
  bool knnSearchable() const { return metric_ != METRIC_NONE; }

  // True iff commits and merges may build an ANN overlay for this field.
  // HAMMING has none: bit columns are small and scanned exactly.
  bool annIndexable() const { return knnSearchable() && metric_ != METRIC_HAMMING; }
};

// How a stored-fields resource compresses its chunks.  codec, the two chunk
// limits are recorded in each segment's resource metadata. The level affects
// compression, and dictionary capacity is schema training policy.
struct StoredChunkFormat {
  // Recorded on disk as one byte.
  enum Codec : uint8_t { LZ4 = 0, ZSTD = 1, LAST = ZSTD };
  static constexpr int DEFAULT_ZSTD_LEVEL = 3;
  static constexpr uint32_t DEFAULT_CHUNK_TARGET = 16 * 1024;
  static constexpr uint32_t DEFAULT_MAX_DOCS_PER_CHUNK = 128;
  // ZSTD is chosen for size, so its defaults trade some per-document read
  // cost for larger chunks.
  static constexpr uint32_t DEFAULT_ZSTD_CHUNK_TARGET = 64 * 1024;
  static constexpr uint32_t DEFAULT_ZSTD_MAX_DOCS_PER_CHUNK = 1024;
  static constexpr uint32_t DEFAULT_DICTIONARY_BYTES = 64 * 1024;

  Codec codec = LZ4;
  int zstdLevel = DEFAULT_ZSTD_LEVEL;
  // Target uncompressed bytes per chunk before flushing.
  uint32_t chunkTarget = DEFAULT_CHUNK_TARGET;
  // Hard cap on docs per chunk.  A chunk flushes when *either* the byte
  // target or this doc count is reached, whichever comes first.
  uint32_t maxDocsPerChunk = DEFAULT_MAX_DOCS_PER_CHUNK;
  // ZSTD only: dictionary training capacity; 0 disables dictionaries.
  uint32_t dictionaryBytes = 0;

  // Same chunk bytes and boundaries: compressed chunks of one format can be
  // copied verbatim into a writer of the other, provided both segments hold
  // the same trained dictionary.  The level is not part of it.
  bool sameLayout(const StoredChunkFormat& o) const {
    return codec == o.codec && chunkTarget == o.chunkTarget && maxDocsPerChunk == o.maxDocsPerChunk;
  }
  bool operator==(const StoredChunkFormat&) const = default;

  // The defaults for a codec.
  static StoredChunkFormat defaults(Codec codec) {
    if (codec == LZ4) return {};
    return {ZSTD, DEFAULT_ZSTD_LEVEL, DEFAULT_ZSTD_CHUNK_TARGET, DEFAULT_ZSTD_MAX_DOCS_PER_CHUNK};
  }
};

// Describes a stored-fields resource (a per-segment column of compressed
// whole-doc chunks).  Registered in the schema under the resource's own name
// (e.g. "_stored_" for the default, "_stored_paragraphs_" for a named family).
// FieldType::storedResource_ names which StoredFieldType a STORED field
// flushes into.  Built from SchemaDef.stored_resources.
class StoredFieldType : public FieldType {
public:
  StoredChunkFormat format_;

  explicit StoredFieldType(std::string_view name, StoredChunkFormat format = {})
    : FieldType(name, FieldType::BIN, FieldType::STORED),
      format_(format) {}
};

} // end namespace
