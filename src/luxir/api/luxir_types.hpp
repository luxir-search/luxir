// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// HAND-WRITTEN concrete classes for luxir_types.proto (Phase 1 spike).
// Mirrors the non-owning instantiation (gen_real_templated/luxir_types.msg.hpp), de-templatized:
// std::string_view / std::span / map_view / optional_indirect_view / indirect_view / std::optional,
// enums in Foo_ namespaces, no <Traits>, no unknown_fields_. Struct ORDER is a strict topological
// sort: span<const X> and (optional_)indirect_view<X> tolerate an incomplete X (break cycles), but
// std::optional<X>, by-value X (variant arms), and map_view<K,X-by-value> need X complete first.
// The generated luxir_types.pb.cpp / .json.cpp bind pb_meta + glz::meta to these by pointer.
// Members within each struct are ordered by DESCENDING ALIGNMENT to minimize padding; pb_meta
// binds by member pointer + explicit tag, so member declaration order is free / independent of
// the wire tags (reordering does not change serialization).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <boost/describe/enum.hpp>
#include <hpp_proto/field_types.hpp> // bytes_view
#include <hpp_proto/indirect_view.hpp>
#include <hpp_proto/optional_indirect.hpp>
// NOTE: this header is the wire MODEL only - no glaze, no <hpp_proto/json.hpp>. Almost every
// engine TU reaches it through Schema.h / Query.h, and the glaze stack costs ~1.5s of frontend
// per TU. JSON codec metadata (the glz from/to overrides + the dialect) lives in
// luxir_types_json.hpp; include that only in TUs that actually serialize.

// ----- map_view: span-of-pairs with a map read API (last-wins find) -----
namespace luxir::api {
template <class K, class V>
struct map_view : std::span<const std::pair<K, V>> {
  using base = std::span<const std::pair<K, V>>;
  using base::base;
  constexpr map_view(base s) noexcept : base(s) {}
  const V *find(const K &k) const {
    for (auto it = this->rbegin(); it != this->rend(); ++it) {
      if (it->first == k) {
        return &it->second;
      }
    }
    return nullptr;
  }
  bool contains(const K &k) const { return find(k) != nullptr; }
  const V &at(const K &k) const { return *find(k); }
};
} // namespace luxir::api

// ----- WKT: google.protobuf.NullValue (Val.null arm) -----
// Its JSON glz (renders null) is in luxir_types_json.hpp.
namespace google::protobuf {
enum class NullValue { NULL_VALUE = 0 };
} // namespace google::protobuf

namespace luxir::api {

// ---- forward declarations (all messages) ----
struct SearchRequest; struct SearchOp; struct ExprOp; struct TopDocs;
struct Diversify; struct MatchedQueries; struct Collapse; struct GroupComponent; struct GroupKey; struct GroupTable;
struct Fusion; struct RrfFusion; struct LinearFusion; struct SourceNormalization; struct SortSpec; struct Query;
struct ToParentQuery; struct ExistsQuery; struct ConstantScoreQuery; struct BoostQuery; struct RescoreQuery; struct KnnQuery; struct Match; struct AnyOfQuery; struct Filter; struct BooleanQuery;
struct PrefixQuery; struct WildcardQuery; struct RegexQuery; struct FuzzyQuery; struct PhraseQuery; struct SimpleQuery; struct RangeQuery;
struct GeoBoxQuery; struct GeoDistanceQuery; struct GeoLatLon; struct GeoRing; struct GeoPolygon; struct GeoPolygonQuery; struct ExprQuery; struct WeightedField; struct Qualifier; struct Typos; struct Relax; struct PhraseOptions; struct MultiMatchQuery;
struct DisMaxQuery; struct PluginQuery; struct PluginOp;
struct SparseQuery;
struct RankFeatureQuery;
struct MatchPhrasePrefixQuery; struct InstantQuery; struct InstantField; struct SimpleField; struct FieldProximity; struct Proximity; struct InstantPrefix; struct Popularity; struct Recency;
struct Warning; struct Error;
struct ExecutionProfile; struct ExecutionProfileOp; struct ExecutionProfilePiece;
struct TermFilter; struct FieldFacet; struct CompositeFacet; struct CompositeSource; struct CalendarGap; struct RangeFacet; struct QueryBucket; struct QueryFacet;
struct Domain; struct SearchResponse; struct DocList; struct FacetResult;
struct CommitParams; struct UpdateRequest; struct UpdateResponse; struct Map;
struct GetRequest; struct DeleteRequest;
struct Patch; struct PatchOp; struct PatchCondition; struct PatchResult;
struct Val; struct ArrVal; struct ArrStr; struct ArrInt; struct ArrFloat;
struct ArrDouble; struct ArrBin; struct ArrArrStr; struct ArrArrInt; struct ArrArrFloat;
struct ArrArrDouble; struct Vector; struct ArrVector;
struct ColStr; struct Column; struct ColVal; struct ColVector; struct MultiVector; struct ColInt;
struct ColFloat; struct ColDouble; struct AnalyzerComponent; struct AnalyzerDef; struct FieldDef; struct MergePolicyDef; struct SegmentOverlayDef; struct SchemaDef;
struct FieldVariants; struct FieldDefaults; struct NormalizerDef; struct VectorAnnDef; struct StoredResourceDef;
struct SchemaRequest; struct SchemaResponse;
struct CreateCollectionRequest; struct CreateCollectionResponse;
struct DeleteCollectionRequest; struct DeleteCollectionResponse; struct ListCollectionsResponse; struct ListTenantsResponse;
struct StatsRequest; struct StatsResponse; struct StatsTotals; struct CollectionStats;
struct ShardStats; struct IndexStats; struct IndexLockStats; struct CommitPhaseStats; struct DeleteLookupStats; struct SegmentStats; struct ColumnZoneStats; struct FieldBytesStats; struct RowSpaceStats; struct AuxStats;
struct QueryCacheStats; struct IndexRamStats; struct ArenaStats; struct JemallocStats; struct FieldMetadataStats; struct FuzzyTablesStats; struct SegmentTableStats; struct MemoryPressureStats; struct MemoryStats; struct ScrubStats; struct InflightRequestStats; struct UncleanExitStats;
struct HistogramStats; struct ActivityStats; struct TransportStats; struct UpdateAdmissionStats; struct ServiceStats; struct SystemStats;
struct HostStats; struct SearchFanoutStats; struct SearchSchedulingStats; struct OutcomeStats; struct CollectionActivityStats; struct ProcessIoStats;
struct ProcessStats; struct CpuTimes; struct HostCpuStats; struct HostMemoryStats; struct NetworkInterfaceStats;
struct TcpStats; struct DiskStats; struct FilesystemStats; struct PressureStats; struct CgroupStats;
struct CgroupMemoryStats; struct CgroupCpuStats; struct CgroupTaskStats;
struct CacheControlRequest; struct CacheControlResponse; struct CacheEntryDump; struct CacheValueDump;
struct ShardCacheControl; struct CollectionCacheControl;
namespace UpdateResponse_ { struct DocError; }
namespace KnnQuery_ { struct Ivf; }
namespace SchemaDef_ { struct IndexSort; namespace IndexSort_ { struct Key; } }
namespace SchemaDef_ { struct AppendOnly; }
namespace VectorAnnDef_ { struct RaBitQ; struct Pq; }

// ---- nested enums (Foo_ namespace; matches generated metadata refs) ----
namespace Error_ {
enum class Kind {
  UNKNOWN = 0, INVALID_REQUEST = 1, NOT_FOUND = 2, ALREADY_EXISTS = 3, FAILED_PRECONDITION = 4,
  RESOURCE_EXHAUSTED = 5, UNAVAILABLE = 6, INTERNAL = 7
};
}
namespace LinearFusion_ {
enum class Normalization { MIN_MAX = 0, NONE = 1, L2 = 2, L1 = 3, MAX = 4, Z_SCORE = 5, DBSF = 6, FIXED = 7, SIGMOID = 8 };
enum class Combination {
  SUM = 0, MNZ = 1, ANZ = 2, MAXIMUM = 3, MINIMUM = 4, MEDIAN = 5,
  ARITHMETIC_MEAN = 6, GEOMETRIC_MEAN = 7, HARMONIC_MEAN = 8
};
enum class Missing { ZERO = 0, SKIP = 1, VALUE = 2 };
}
namespace Collapse_ { enum class MissingPolicy { EXPAND = 0, GROUP = 1, DROP = 2 }; }
namespace FieldFacet_ { enum class CountUnit { DOCS = 0, GROUPS = 1 }; }
namespace RangeFacet_ { enum class Bounds { EXPLICIT = 0, DATA = 1 }; }
namespace GroupComponent_ { enum class Type { STRING = 0, ID = 1, INT = 2, DATE = 3, BOOLEAN = 4, DECIMAL = 5, IP = 6 }; }
namespace SortSpec_ {
enum class SortDir { UNKNOWN = 0, ASC = 1, DESC = 2 };
enum class SortMode { MODE_UNSET = 0, MIN = 1, MAX = 2, SUM = 3, AVG = 4, MEDIAN = 5 };
}
namespace RangeQuery_ {
enum class Relation { INTERSECTS = 0, CONTAINS = 1, WITHIN = 2 };
BOOST_DESCRIBE_ENUM(Relation, INTERSECTS, CONTAINS, WITHIN)
}
// Enums an expr callable takes as an argument also describe the values it
// accepts (ExprFunctions.h); keep each list beside its enum.
namespace Match_ {
enum class Operator { OPERATOR_UNSPECIFIED = 0, OR = 1, AND = 2 };
BOOST_DESCRIBE_ENUM(Operator, AND, OR)
}
namespace MultiMatchQuery_ {
enum class Mode { COMBINED = 0, PER_FIELD = 1 };
BOOST_DESCRIBE_ENUM(Mode, COMBINED, PER_FIELD)
}
namespace Relax_ {
enum class Drop : std::int32_t { ANY = 0, LAST = 1, FIRST = 2 };
BOOST_DESCRIBE_ENUM(Drop, ANY, LAST, FIRST)
}
namespace CalendarGap_ {
enum class Unit { UNKNOWN = 0, DAY = 1, WEEK = 2, MONTH = 3, QUARTER = 4, YEAR = 5 };
}
namespace UpdateResponse_ { enum class Status { UNKNOWN = 0, OK = 1, PARTIAL = 2, ERROR = 3 }; }
namespace Patch_ { enum class Exists { ANY = 0, MUST = 1, MUST_NOT = 2 }; }
namespace PatchOp_ {
enum class Op {
  SET = 0, UNSET = 1, MERGE = 2, REPLACE = 3, INCREMENT = 4, MULTIPLY = 5, MIN = 6, MAX = 7,
  APPEND = 8, APPEND_UNIQUE = 9, REMOVE_VALUES = 10
};
}
namespace PatchCondition_ { enum class Op { EQ = 0, NE = 1, LT = 2, LTE = 3, GT = 4, GTE = 5, EXISTS = 6, MISSING = 7 }; }
namespace PatchResult_ {
enum class Status {
  UNKNOWN = 0, UPDATED = 1, CREATED = 2, NOOP = 3, DELETED = 4, SKIPPED = 5, NOT_FOUND = 6,
  CONFLICT = 7, SUPERSEDED = 8, ERROR = 9
};
}
enum class VectorMetric { NONE = 0, L2 = 1, IP = 2, COSINE = 3, HAMMING = 4 };
enum class VectorEncoding { F32 = 0, F16 = 1, BF16 = 2, SQ8 = 3, BIT = 4 };
enum class DocFormat { DEFAULT = 0, ROWS = 1, COLUMNS = 2, ADAPTIVE = 3 };
enum class RequestFlagBit { DATE_MODE_LOW_BIT = 0, DATE_MODE_HIGH_BIT = 1, INT64_STR_BIT = 2, ESTIMATE_COUNT_BIT = 3, DECIMAL_SCALED_BIT = 4 };
enum class ResponseFormat { ENVELOPE = 0, DOCS = 1 };
enum class SelectionMode { ANY = 0, ALL = 1 };
enum class FuzzyRewrite { TOP_TERMS_BLENDED_FREQS = 0, TOP_TERMS = 1, TOP_TERMS_BOOST = 2, CONSTANT_SCORE = 3 };
BOOST_DESCRIBE_ENUM(FuzzyRewrite, TOP_TERMS_BLENDED_FREQS, TOP_TERMS, TOP_TERMS_BOOST, CONSTANT_SCORE)
namespace FieldDef_ {
enum class FieldClass { STRING = 0, TEXT = 1, INT = 2, FLOAT = 3, DOUBLE = 4, ID = 6, VECTOR = 7, DATE = 8, GEO_POINT = 9, SPARSE_VECTOR = 10, BOOLEAN = 11, IP = 12, DECIMAL = 13, NESTED = 14,
                        LONG_RANGE = 18, DOUBLE_RANGE = 19, DATE_RANGE = 20, LOCAL_DATE = 21, FLATTENED = 17 };
enum class MultiMode { SINGLE = 0, DEFAULT = 1, SET = 2, ARRAY = 3 };
enum class IndexMode { NONE = 0, MATCH = 1, RANGE = 2 };
enum class LongTerms { TRUNCATE = 0, REJECT = 1, HASH128 = 2 };
enum class IndexOptions { DOCS = 0, FREQS = 1, POSITIONS = 2 };
enum class DateUnit { MS = 0, NS = 1 };
}
namespace VectorAnnDef_ { enum class Codec { RABITQ = 0, PQ = 1 }; }
namespace StoredResourceDef_ {
enum class Codec { LZ4 = 0, ZSTD = 1 };
enum class Layout { INLINE = 0, SEPARATED = 1 };
}
namespace SchemaRequest_ { enum class Mode { SET = 0, REPLACE_ALL = 1 }; }
namespace SchemaDef_ { enum class IdMode { ALLOW_MISSING = 0, GENERATE = 1, REQUIRE = 2 }; }

// ===================== message definitions (strict topological order) =====================

struct RrfFusion { std::optional<int32_t> k; };
struct SourceNormalization {
  std::optional<double> min;
  std::optional<double> max;
  std::optional<double> scale;
  std::optional<double> midpoint;
  LinearFusion_::Normalization normalization = LinearFusion_::Normalization::MIN_MAX;
};
struct LinearFusion {
  using Normalization = luxir::api::LinearFusion_::Normalization;
  using Combination = luxir::api::LinearFusion_::Combination;
  using Missing = luxir::api::LinearFusion_::Missing;
  std::optional<double> min;
  std::optional<double> max;
  std::optional<double> scale;
  std::optional<double> midpoint;
  std::optional<double> missing_value;
  map_view<std::string_view, ::hpp_proto::indirect_view<SourceNormalization>> per_source;
  Normalization normalization = Normalization::MIN_MAX;
  Combination combination = Combination::SUM;
  Missing missing = Missing::ZERO;
};
struct CalendarGap {
  using Unit = luxir::api::CalendarGap_::Unit;
  int32_t n = 0;
  Unit unit = Unit::UNKNOWN;
};
struct SortSpec {
  using SortDir = luxir::api::SortSpec_::SortDir;
  using SortMode = luxir::api::SortSpec_::SortMode;
  std::string_view expr;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> vars;
  ::hpp_proto::optional_indirect_view<Val> missing;
  SortDir dir = SortDir::UNKNOWN;
  SortMode mode = SortMode::MODE_UNSET;
};
struct ExistsQuery { std::string_view field; };
struct PrefixQuery {
  std::string_view field;
  std::string_view prefix;
  bool case_insensitive = false;
  int32_t max_expansions = 0;
};
struct WildcardQuery {
  std::string_view field;
  std::string_view pattern;
  bool case_insensitive = false;
};
struct RegexQuery {
  std::string_view field;
  std::string_view pattern;
  bool case_insensitive = false;
};
struct FuzzyQuery {
  std::string_view field;
  std::string_view term;
  std::optional<std::string_view> fuzziness;
  std::optional<std::int32_t> max_edits;
  std::optional<std::int32_t> prefix_length;
  int32_t max_expansions = 0;
  FuzzyRewrite rewrite = FuzzyRewrite::TOP_TERMS_BLENDED_FREQS;
  int32_t rewrite_size = 0;
  std::optional<bool> transpositions;
};
struct PhraseQuery {
  std::string_view field;
  std::string_view text;
  std::span<const std::string_view> words;
  std::span<const std::string_view> terms;
  std::span<const ::hpp_proto::bytes_view> terms_bin;
  int32_t slop = 0;
  std::span<const std::int32_t> positions;
  std::string_view analyzer;
};
struct MatchPhrasePrefixQuery {
  std::string_view field;
  std::string_view text;
  int32_t slop = 0;
  int32_t max_expansions = 0;
};
struct AllReplicas {};
struct ReplicaRequirement { std::variant<std::monostate, uint32_t, AllReplicas> kind; };
struct CommitParams {
  uint64_t commit_within_ms = 0;
  std::span<const std::string_view> build_aux_indexes;
  bool wait_for_merges = false;
  uint32_t max_segments = 0;
  bool respect_merge_caps = false;
  std::optional<ReplicaRequirement> wait_for_replicas;
  std::optional<uint64_t> wait_for_replicas_timeout_ms;
  bool wait_for_bucket = false;
  std::optional<uint64_t> wait_for_bucket_timeout_ms = {};
};

struct Error {
  using Kind = luxir::api::Error_::Kind;
  map_view<std::string_view, std::string_view> fields;
  std::string_view code;
  std::string_view message;
  Kind kind = Kind::UNKNOWN;                                    // align 4 (enum)
};

namespace UpdateResponse_ {
struct DocError { std::string_view id; std::optional<Error> error; int32_t index = 0; };
} // namespace UpdateResponse_

namespace ReplicaResult_ { enum class Outcome { SATISFIED = 0, TIMED_OUT = 1, CANCELLED = 2 }; }
struct ReplicaResult {
  using Outcome = ReplicaResult_::Outcome;
  std::optional<uint32_t> wanted;
  std::optional<uint32_t> serving;
  std::optional<Outcome> outcome;
};

namespace BucketResult_ { enum class Outcome { SATISFIED = 0, TIMED_OUT = 1, CANCELLED = 2 }; }
struct BucketResult {
  using Outcome = BucketResult_::Outcome;
  std::optional<uint64_t> generation;
  std::optional<Outcome> outcome;
  std::string_view reason;
};

struct CollectionCommit {
  std::string_view commit;
  std::optional<ReplicaResult> replicas;
  std::optional<Error> error;
  std::optional<BucketResult> bucket = {};
};

struct PatchResult {
  using Status = luxir::api::PatchResult_::Status;
  std::string_view id;
  uint64_t version = 0;
  std::optional<Error> error;
  int32_t index = 0;
  Status status = Status::UNKNOWN;                              // align 4 (enum)
};

struct UpdateResponse {
  using Status = luxir::api::UpdateResponse_::Status;
  using DocError = luxir::api::UpdateResponse_::DocError;
  std::string_view commit;
  std::optional<ReplicaResult> replicas;
  std::optional<BucketResult> bucket = {};
  map_view<std::string_view, CollectionCommit> commits;
  std::string_view request_id;
  uint64_t update_version = 0;
  uint64_t writer_epoch = 0;
  std::span<const std::string_view> ids;
  std::span<const DocError> errors;
  int64_t total_errors = 0;
  uint64_t took_us = 0;
  std::span<const PatchResult> patch_results;
  std::optional<Error> error;
  Status status = Status::UNKNOWN;                              // align 4 (enum)
};

struct ArrStr { std::span<const std::string_view> v; };
struct ArrInt { std::span<const std::int64_t> v; };
struct ArrFloat { std::span<const float> v; };
struct ArrDouble { std::span<const double> v; };
struct ArrBin { std::span<const ::hpp_proto::bytes_view> v; };
struct ColStr { std::string_view missing_val; std::span<const std::string_view> v; };
struct ColInt { int64_t missing_val = 0; std::span<const std::int64_t> v; };
struct ColFloat { float missing_val = 0.0f; std::span<const float> v; };
struct ColDouble { double missing_val = 0.0; std::span<const double> v; };

struct AnalyzerComponent {
  std::string_view name;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> params;
};
struct AnalyzerDef {                                              // needs AnalyzerComponent
  std::optional<AnalyzerComponent> tokenizer;
  std::span<const AnalyzerComponent> filters;
  std::span<const AnalyzerComponent> char_filters;
  std::string_view name;
};
struct FieldVariants {
  map_view<std::string_view, ::hpp_proto::indirect_view<FieldDef>> entries;
};
struct FieldDefaults {
  std::optional<std::string_view> search;
  std::optional<std::string_view> value;
  std::optional<std::string_view> sort;
};
struct NormalizerDef {
  std::span<const AnalyzerComponent> filters;
};
namespace VectorAnnDef_ {
struct RaBitQ { std::optional<int32_t> bits; std::optional<int32_t> query_bits; };
struct Pq { std::optional<int32_t> m; std::optional<int32_t> bits; };
} // namespace VectorAnnDef_
struct VectorAnnDef {
  using Codec = luxir::api::VectorAnnDef_::Codec;
  using RaBitQ = luxir::api::VectorAnnDef_::RaBitQ;
  using Pq = luxir::api::VectorAnnDef_::Pq;
  std::optional<RaBitQ> rabitq;                                 // align 4
  std::optional<Pq> pq;
  std::optional<Codec> codec;
  std::optional<int32_t> nlist;
};
struct FieldDef {
  using FieldClass = luxir::api::FieldDef_::FieldClass;
  using MultiMode = luxir::api::FieldDef_::MultiMode;
  using IndexMode = luxir::api::FieldDef_::IndexMode;
  using LongTerms = luxir::api::FieldDef_::LongTerms;
  using IndexOptions = luxir::api::FieldDef_::IndexOptions;
  using DateUnit = luxir::api::FieldDef_::DateUnit;
  using Metric = luxir::api::VectorMetric;
  using Encoding = luxir::api::VectorEncoding;
  std::string_view parent;
  std::optional<AnalyzerDef> analyzer;                          // align 8
  std::optional<std::string_view> stored_resource;
  std::optional<FieldVariants> variants;
  std::optional<FieldDefaults> defaults;
  std::optional<NormalizerDef> normalizer;
  std::optional<AnalyzerComponent> plugin_type;
  std::optional<VectorAnnDef> ann;                              // align 4
  std::optional<FieldClass> type;                               // align 4 (enum)
  std::optional<IndexMode> index;                               // align 4 (enum)
  std::optional<LongTerms> long_terms;                          // align 4 (enum)
  std::optional<std::int32_t> scale;
  std::optional<IndexOptions> index_options;                    // align 4 (enum)
  std::optional<DateUnit> unit;                                // align 4 (enum)
  std::optional<float> k1;                                      // align 4
  std::optional<float> b;                                       // align 4
  std::optional<std::int32_t> dims;                             // align 4
  std::optional<std::int32_t> truncate_dims;                    // align 4
  std::optional<std::int32_t> depth_limit;                      // align 4
  std::optional<std::int32_t> ignore_above;                     // align 4
  std::optional<Metric> metric;                                 // align 4 (enum)
  std::optional<Encoding> encoding;                             // align 4 (enum)
  std::optional<MultiMode> multi;
  std::optional<bool> column;                                   // align 1 (optional<bool>s)
  std::optional<bool> stored;
  std::optional<bool> normalized;
  std::optional<bool> normalize_on_write;
  std::optional<bool> norms;
  std::optional<bool> offsets;
  std::optional<bool> endpos;
  std::optional<bool> stored_phrases;
  std::optional<bool> ignore_malformed;
  std::optional<bool> ignore_z_value;
  std::optional<bool> reverse_map;
  std::optional<bool> stored_copy;
  std::optional<bool> coerce;
};
struct AuxStats {
  std::string_view kind;
  std::string_view field;
  std::string_view name;
  std::string_view gen;
  uint64_t commit_time = 0;
  uint64_t built_core_gen = 0;
  uint64_t bytes = 0;
  std::span<const std::string_view> files;
};
struct QueryCacheStats {
  uint64_t max_bytes = 0;
  uint64_t resident_bytes = 0;
  uint64_t metadata_bytes = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t admissions = 0;
  uint64_t builds = 0;
  uint64_t byproduct_inserts = 0;
  uint64_t publish_rejects = 0;
  uint64_t evictions = 0;
  uint64_t purges = 0;
  uint64_t oversized_key_bypasses = 0;
  uint64_t reader_stable_hits = 0;
  uint64_t reader_stable_refreshes = 0;
  uint64_t reader_stable_retires = 0;
  uint64_t build_attempts = 0;
  uint64_t unrepaid_evictions = 0;
  uint64_t population_deferred = 0;
  uint64_t capacity_deferred = 0;
  uint64_t assumed_charges = 0;
  uint64_t observed_charges = 0;
  uint64_t build_us = 0;
  uint64_t estimated_saved_us = 0;
  uint64_t unpaid_build_us = 0;
  uint64_t assumed_credits = 0;
  uint64_t observed_credits = 0;
  uint64_t outstanding_debt_us = 0;
  bool enabled = false;
};
struct StorageRamStats { uint64_t used_bytes = 0; uint64_t limit_bytes = 0; };
struct IndexRamStats {
  uint64_t limit_bytes = 0;
  uint64_t reserved_bytes = 0;
  uint64_t draining_bytes = 0;
  uint64_t pending_merge_bytes = 0;
  uint64_t retained_delete_bytes = 0;
  bool admission_held = false;
};
struct ArenaStats {
  uint64_t allocated_bytes = 0;
  uint64_t resident_bytes = 0;
};
struct JemallocStats {
  std::string_view version;
  uint64_t allocated_bytes = 0;
  uint64_t active_bytes = 0;
  uint64_t metadata_bytes = 0;
  uint64_t resident_bytes = 0;
  uint64_t mapped_bytes = 0;
  uint64_t retained_bytes = 0;
  uint64_t dirty_bytes = 0;
  ArenaStats indexing;
  ArenaStats big_buffer;
};
struct FieldMetadataStats {
  uint64_t bytes = 0;
  uint64_t directories = 0;
  uint64_t directory_bytes = 0;
  uint64_t pages = 0;
  uint64_t page_bytes = 0;
  uint64_t entries = 0;
  uint64_t entry_bytes = 0;
  uint64_t opened_pages = 0;
  uint64_t opened_page_bytes = 0;
  uint64_t opened_entries = 0;
  uint64_t opened_entry_bytes = 0;
  uint64_t names = 0;
  uint64_t name_bytes = 0;
  uint64_t live_views = 0;
  uint64_t live_view_bytes = 0;
};
struct FuzzyTablesStats {
  uint64_t tables = 0;
  uint64_t bytes = 0;
  std::optional<uint64_t> max_bytes;
  uint64_t refused = 0;
  uint64_t evicted = 0;
  uint64_t lookups_with_table = 0;
  uint64_t lookups_without_table = 0;
};
struct SegmentTableStats {
  uint64_t tables = 0;
  uint64_t bytes = 0;
  uint64_t max_bytes = 0;
  uint64_t ready_bytes = 0;
  uint64_t peak_bytes = 0;
  uint64_t refused = 0;
  uint64_t evicted = 0;
  uint64_t lookups_with_table = 0;
  uint64_t lookups_without_table = 0;
};
struct RangeCacheStats {
  std::string_view mode;
  bool draining = false;
  uint64_t headroom_requests = 0;
  uint64_t headroom_reserve_bytes = 0;
  uint64_t switch_time_ns = 0;
  std::string_view switch_reason;
  uint64_t drain_ns = 0;
  uint64_t drain_admission_failures = 0;
  uint64_t closed_grace_bytes = 0;
  uint64_t capacity_bytes = 0;
  uint64_t chunk_bytes = 0;
  uint64_t charged_bytes = 0;
  uint64_t peak_charged_bytes = 0;
  uint64_t engine_bytes = 0;
  uint64_t resident_bytes = 0;
  uint64_t loading_bytes = 0;
  uint64_t stale_chunks = 0;
  uint64_t files = 0;
  uint64_t fetches = 0;
  uint64_t fetch_bytes = 0;
  uint64_t fetch_failures = 0;
  uint64_t fetch_retries = 0;
  uint64_t joins = 0;
  uint64_t gap_bytes = 0;
  uint64_t advisory_dropped = 0;
  uint64_t admission_attempts = 0;
  uint64_t admission_waits = 0;
  uint64_t admission_failures = 0;
  uint64_t passes = 0;
  uint64_t discarded_chunks = 0;
};
struct MemoryPressureStats {
  std::string_view state;
  std::string_view source;
  uint64_t used_bytes = 0;
  uint64_t limit_bytes = 0;
  double soft_ratio = 0;
  double hard_ratio = 0;
  uint64_t transitions = 0;
  uint64_t rejected_updates_soft = 0;
  uint64_t rejected_updates_hard = 0;
  uint64_t rejected_update_batches = 0;
  uint64_t rejected_searches = 0;
};
struct MemoryStats {
  IndexRamStats indexing_budget;
  StorageRamStats storage_ram;
  std::optional<JemallocStats> jemalloc;
  FieldMetadataStats field_metadata;
  FuzzyTablesStats fuzzy_tables;
  SegmentTableStats word_rows;
  SegmentTableStats column_codes;
  MemoryPressureStats pressure;
  uint64_t node_budget_bytes = 0;
  uint64_t search_request_limit_bytes = 0;
  uint64_t schema_cache_bytes = 0;
  uint64_t search_node_request_bytes = 0;
  uint64_t search_node_request_limit_bytes = 0;
  uint64_t search_node_request_rejected = 0;
  uint64_t live_docs_heaps = 0;
  uint64_t live_docs_heap_bytes = 0;
  std::optional<RangeCacheStats> range_cache;
};
struct StatsTotals {
  uint64_t collections = 0;
  uint64_t shards = 0;
  uint64_t segments = 0;
  uint64_t committed_segments = 0;
  uint64_t max_docs = 0;
  uint64_t live_docs = 0;
  uint64_t deleted_docs = 0;
  std::optional<uint64_t> bytes;
  uint64_t committed_bytes = 0;
};
struct FieldBytesStats {
  std::string_view field;
  std::string_view type;
  uint32_t segments = 0;
  uint64_t bytes = 0;
  uint64_t terms_bytes = 0;
  uint64_t term_index_bytes = 0;
  uint64_t postings_bytes = 0;
  uint64_t positions_bytes = 0;
  uint64_t norms_bytes = 0;
  uint64_t docs_with_field_bytes = 0;
  uint64_t column_bytes = 0;
  uint64_t column_index_bytes = 0;
  uint64_t points_bytes = 0;
  uint64_t stored_bytes = 0;
  uint64_t vector_bytes = 0;
  uint64_t vector_index_bytes = 0;
  uint64_t docs = 0;
  uint64_t values = 0;
  uint64_t terms = 0;
  uint64_t postings = 0;
  uint64_t positions = 0;
};
struct RowSpaceStats {
  std::string_view path;
  uint64_t ends_bytes = 0;
  uint64_t owners_bytes = 0;
  int32_t max_doc = 0;
};
struct ColumnZoneStats {
  std::string_view field;
  uint64_t values = 0;
  uint64_t blocks = 0;
  int64_t min = 0;
  int64_t max = 0;
  double mean_block_span = 0;
  double tight_blocks = 0;
  double zone_overlap = 0;
  uint64_t offset_blocks = 0;
  uint64_t linear_blocks = 0;
  uint64_t raw_blocks = 0;
  uint64_t dict_blocks = 0;
  uint64_t runs_blocks = 0;
  uint64_t patched_blocks = 0;
  double bits_per_value = 0;
};
struct SegmentStats {
  std::string_view seg;
  std::string_view live_gen;
  std::string_view index_sort;
  uint64_t schema_gen = 0;
  uint64_t min_update_version = 0;
  uint64_t max_update_version = 0;
  uint64_t first_commit_time = 0;
  uint64_t bytes = 0;
  std::span<const AuxStats> overlays;
  std::span<const RowSpaceStats> spaces;
  std::span<const ColumnZoneStats> columns;
  int32_t max_doc = 0;
  int32_t live_docs = 0;
  int32_t deleted_docs = 0;
  uint32_t merge_level = 0;
  bool committed = false;
  bool merging = false;
  bool terminal = false;
};
struct HistogramStats {
  std::span<const uint64_t> counts;
  double sum = 0;
  uint64_t count = 0;
};
struct IndexLockStats {
  HistogramStats hold;
  HistogramStats wait;
  std::string_view max_hold_site;
  uint64_t max_hold_us = 0;
  uint64_t long_holds = 0;
  uint64_t max_wait_us = 0;
  uint64_t long_waits = 0;
  uint64_t segment_opens = 0;
  uint64_t locked_segment_opens = 0;
  uint64_t locked_segment_open_us = 0;
};
struct CommitPhaseStats {
  uint64_t commits = 0;
  uint64_t queued_us = 0;
  uint64_t deletes_us = 0;
  uint64_t prepare_us = 0;
  uint64_t overlays_us = 0;
  uint64_t sync_us = 0;
  uint64_t publish_us = 0;
  uint64_t cleanup_us = 0;
  uint64_t max_us = 0;
  uint64_t synced_files = 0;
};
struct DeleteLookupStats {
  uint64_t segments = 0;
  uint64_t offered = 0;
  uint64_t clipped = 0;
  uint64_t unindexed = 0;
  uint64_t filtered = 0;
  uint64_t probed = 0;
  uint64_t found = 0;
};
struct SnapshotFreshnessStats {
  uint64_t poll_interval_ms = 0;
  uint64_t admission_margin_ms = 0;
  uint64_t retention_ms = 0;
  bool observed = false;
  bool admissible = false;
  uint64_t observation_age_ms = 0;
  uint64_t refresh_lag_ms = 0;
  uint64_t observations = 0;
  uint64_t refresh_failures = 0;
  uint64_t rejected_admissions = 0;
};
struct IndexStats {
  StatsTotals totals;
  uint64_t commit_time = 0;
  uint64_t index_gen = 0;
  uint64_t core_gen = 0;
  uint64_t update_version = 0;
  uint64_t schema_gen = 0;
  uint64_t active_merges = 0;
  uint64_t snapshot_pins = 0;
  uint64_t pin_retained_bytes = 0;
  uint64_t pin_idle_drops = 0;
  uint64_t pin_budget_drops = 0;
  std::optional<SnapshotFreshnessStats> freshness;
  std::optional<IndexLockStats> index_lock;
  std::optional<CommitPhaseStats> commit_phases;
  std::optional<DeleteLookupStats> delete_lookups;
  uint64_t unattributed_bytes = 0;
  uint64_t inverters_busy = 0;
  uint64_t inverters_idle = 0;
  uint64_t inverters_flushing = 0;
  uint64_t retained_delete_bytes = 0;
  uint64_t reclaim_merges = 0;
  uint64_t vector_overlay_builds_running = 0;
  uint64_t writer_epoch = 0;
  uint64_t accepted_update_version = 0;
  uint64_t durable_update_version = 0;
  uint64_t pending_update_version = 0;
  std::span<const AuxStats> aux_indexes;
  QueryCacheStats query_cache;
  std::span<const SegmentStats> segments;
  std::span<const FieldBytesStats> field_bytes;
  uint64_t held_update_batches = 0;
  uint64_t held_update_batches_total = 0;
  uint64_t held_update_longest_wait_us = 0;
};
struct ShardStats {
  IndexStats index;
  uint32_t shard_id = 0;
};
struct OutcomeStats {
  double seconds = 0;
  uint64_t ok = 0;
  uint64_t error = 0;
  uint64_t cancelled = 0;
};
struct CollectionActivityStats {
  OutcomeStats searches;
  OutcomeStats index_batches;
  OutcomeStats commits;
  uint64_t documents_accepted = 0;
  uint64_t documents_rejected = 0;
  uint64_t delete_ids_accepted = 0;
};
struct BucketSyncStatus {
  uint64_t local_generation = 0;
  uint64_t bucket_generation = 0;
  uint64_t bytes_pending = 0;
  std::optional<double> seconds_since_in_sync;
  std::string_view state;
  std::string_view last_error;
};
struct BucketCleanupStatus {
  uint64_t keys_removed = 0;
  uint64_t bytes_removed = 0;
  std::string_view last_error;
};
struct CollectionStats {
  std::optional<CollectionActivityStats> activity;
  uint64_t storage_ram_bytes = 0;
  std::string_view name;
  std::string_view tenant;
  StatsTotals totals;
  uint64_t schema_gen = 0;
  std::span<const ShardStats> shards;
  std::optional<Error> error;
  std::optional<BucketSyncStatus> bucket_sync;
};
struct StatsRequest {
  std::string_view collection;
  std::string_view tenant;
  bool segments = false;
  bool collections = false;
  bool files = false;
  bool system = false;
  bool host = false;
  bool field_bytes = false;
  bool columns = false;
};
struct FollowerStatus {
  std::string_view follower;
  std::string_view tenant;
  std::string_view collection;
  std::string_view commit;
  uint64_t last_seen = 0;
  std::optional<uint64_t> lag;
};
struct ReplicationCatalogEntry {
  std::string_view manifest_xxh3;
  std::string_view commit;
  std::string_view tenant;
  std::string_view collection;
  bool available = false;
};
struct ReplicationTenant { std::string_view tenant; uint64_t revision = 0; };
struct ReplicationCatalog {
  std::string_view boot;
  std::string_view cursor;
  std::span<const ReplicationCatalogEntry> collections;
  std::span<const ReplicationTenant> tenants;
};
struct ReplicationInstalled {
  std::string_view follower;
  std::string_view tenant;
  std::string_view collection;
  std::string_view commit;
};
namespace ReplicationCollectionStatus_ { enum class State { SYNCING = 0, SERVING = 1, WAITING = 2, STALE = 3, ORPHAN = 4, ERROR = 5 }; }
struct ReplicationCollectionStatus {
  using State = ReplicationCollectionStatus_::State;
  std::string_view name;
  std::string_view tenant;
  std::string_view source_commit;
  std::string_view serving_commit;
  std::optional<State> state;
  uint64_t bytes_downloaded = 0;
  uint64_t bytes_total = 0;
  std::string_view last_error;
  uint64_t next_retry = 0;
};
struct ReplicationStatus {
  std::span<const FollowerStatus> followers;
  std::string_view source;
  std::string_view follower;
  std::optional<bool> connected;
  uint64_t last_contact = 0;
  std::span<const ReplicationCollectionStatus> collections;
};
struct ActivityStats {
  HistogramStats duration;
  int64_t in_flight = 0;
  uint64_t ok = 0;
  uint64_t error = 0;
  uint64_t cancelled = 0;
};
struct TransportStats {
  map_view<std::string_view, ActivityStats> operations;
  map_view<std::string_view, uint64_t> errors;
  uint64_t received_bytes = 0;
  uint64_t sent_bytes = 0;
  uint64_t stream_pauses = 0;
  uint64_t connections = 0;
  int64_t io_threads = 0;
  uint64_t rejected_connections = 0;
  uint64_t accept_errors = 0;
  uint64_t header_timeouts = 0;
  uint64_t body_timeouts = 0;
  uint64_t idle_timeouts = 0;
  uint64_t buffered_body_bytes = 0;
  uint64_t buffered_body_rejections = 0;
};
struct UpdateAdmissionStats {
  int64_t in_flight = 0;
  int64_t in_flight_bytes = 0;
  int64_t max_in_flight = 0;
  int64_t max_bytes = 0;
  uint64_t rejected = 0;
  uint64_t paused = 0;
};
struct SearchFanoutStats {
  uint64_t parallel_searches = 0;
  uint64_t published = 0;
  uint64_t shares = 0;
  uint64_t no_split = 0;
  uint64_t capped = 0;
  uint64_t siblings_only = 0;
  uint64_t saturated = 0;
};
struct SearchSchedulingStats {
  uint64_t receiver = 0;
  uint64_t light = 0;
  uint64_t queued = 0;
  uint64_t light_waiting = 0;
  uint64_t queue_waiting = 0;
  uint64_t queue_running = 0;
  uint64_t light_threads = 0;
  HistogramStats light_wait;
  HistogramStats queue_wait;
  HistogramStats receiver_held;
};
struct ServiceStats {
  std::string_view version;
  std::string_view cpu_target;
  std::string_view source_commit;
  std::string_view faiss_simd;
  std::string_view blas_core;
  std::span<const double> request_duration_bounds;
  std::span<const double> background_duration_bounds;
  TransportStats http;
  TransportStats grpc;
  UpdateAdmissionStats update_admission;
  ActivityStats search;
  map_view<std::string_view, uint64_t> document_errors;
  HistogramStats search_execution;
  HistogramStats search_queue_wait;
  HistogramStats update_wait;
  uint64_t search_resource_exhausted = 0;
  uint64_t search_warnings = 0;
  uint64_t search_read_rounds = 0;
  uint64_t search_read_ranges = 0;
  uint64_t search_read_bytes = 0;
  uint64_t search_source_requests = 0;
  uint64_t search_source_bytes = 0;
  ActivityStats index_batches;
  uint64_t documents_accepted = 0;
  uint64_t documents_rejected = 0;
  uint64_t delete_ids_accepted = 0;
  map_view<std::string_view, uint64_t> patches;
  ActivityStats flush;
  ActivityStats commit;
  ActivityStats merge_publish;
  ActivityStats delete_pass;
  ActivityStats merge;
  ActivityStats vector_build;
  ActivityStats fuzzy_table_build;
  ActivityStats word_rows_build;
  ActivityStats column_codes_build;
  ActivityStats reader_refresh;
  ActivityStats reader_wait;
  uint64_t control_threads = 0;
  uint64_t control_busy = 0;
  uint64_t control_queued = 0;
  uint64_t control_completed = 0;
  SearchFanoutStats search_fanout;
  SearchSchedulingStats search_scheduling;
  bool read_only = false;
};
struct ProcessStats {
  double cpu_seconds = 0;
  double start_time_seconds = 0;
  int64_t max_fds = 0;
  uint64_t resident_bytes = 0;
  uint64_t virtual_bytes = 0;
  uint64_t swap_bytes = 0;
  uint64_t resident_anonymous_bytes = 0;
  uint64_t resident_file_bytes = 0;
  uint64_t resident_shared_bytes = 0;
  uint64_t resident_peak_bytes = 0;
  uint64_t threads = 0;
  uint64_t voluntary_context_switches = 0;
  uint64_t involuntary_context_switches = 0;
  uint64_t minor_page_faults = 0;
  uint64_t major_page_faults = 0;
  uint64_t open_fds = 0;
};
struct ProcessIoStats {
  uint64_t disk_read_bytes = 0;
  uint64_t disk_written_bytes = 0;
  uint64_t io_read_bytes = 0;
  uint64_t io_written_bytes = 0;
  uint64_t io_read_calls = 0;
  uint64_t io_write_calls = 0;
};
struct CpuTimes {
  std::string_view cpu;
  double user = 0;
  double nice = 0;
  double system = 0;
  double idle = 0;
  double iowait = 0;
  double irq = 0;
  double softirq = 0;
  double steal = 0;
};
struct HostCpuStats {
  std::span<const CpuTimes> cpus;
  double boot_time_seconds = 0;
  double load1 = 0;
  double load5 = 0;
  double load15 = 0;
  uint64_t context_switches = 0;
  uint64_t forks = 0;
  uint64_t procs_running = 0;
  uint64_t procs_blocked = 0;
  uint64_t filefd_allocated = 0;
  uint64_t filefd_maximum = 0;
};
struct HostMemoryStats {
  uint64_t total_bytes = 0;
  uint64_t free_bytes = 0;
  uint64_t available_bytes = 0;
  uint64_t buffers_bytes = 0;
  uint64_t cached_bytes = 0;
  uint64_t swap_cached_bytes = 0;
  uint64_t swap_total_bytes = 0;
  uint64_t swap_free_bytes = 0;
  uint64_t dirty_bytes = 0;
  uint64_t writeback_bytes = 0;
  uint64_t mapped_bytes = 0;
  uint64_t shmem_bytes = 0;
  uint64_t slab_bytes = 0;
  uint64_t slab_reclaimable_bytes = 0;
  uint64_t slab_unreclaimable_bytes = 0;
  uint64_t page_tables_bytes = 0;
  uint64_t kernel_stack_bytes = 0;
  uint64_t anon_pages_bytes = 0;
  uint64_t page_faults = 0;
  uint64_t major_page_faults = 0;
  uint64_t swap_in_pages = 0;
  uint64_t swap_out_pages = 0;
  uint64_t oom_kills = 0;
};
struct NetworkInterfaceStats {
  std::string_view device;
  uint64_t receive_bytes = 0;
  uint64_t receive_packets = 0;
  uint64_t receive_errs = 0;
  uint64_t receive_drop = 0;
  uint64_t receive_fifo = 0;
  uint64_t receive_frame = 0;
  uint64_t receive_compressed = 0;
  uint64_t receive_multicast = 0;
  uint64_t transmit_bytes = 0;
  uint64_t transmit_packets = 0;
  uint64_t transmit_errs = 0;
  uint64_t transmit_drop = 0;
  uint64_t transmit_fifo = 0;
  uint64_t transmit_colls = 0;
  uint64_t transmit_carrier = 0;
  uint64_t transmit_compressed = 0;
};
struct TcpStats {
  uint64_t curr_estab = 0;
  uint64_t retrans_segs = 0;
  uint64_t in_errs = 0;
  uint64_t out_rsts = 0;
  uint64_t attempt_fails = 0;
};
struct DiskStats {
  std::string_view device;
  double read_time_seconds = 0;
  double write_time_seconds = 0;
  double io_time_seconds = 0;
  double io_time_weighted_seconds = 0;
  uint64_t reads_completed = 0;
  uint64_t reads_merged = 0;
  uint64_t read_bytes = 0;
  uint64_t writes_completed = 0;
  uint64_t writes_merged = 0;
  uint64_t written_bytes = 0;
  uint64_t io_now = 0;
};
struct FilesystemStats {
  std::string_view path;
  uint64_t size_bytes = 0;
  uint64_t free_bytes = 0;
  uint64_t avail_bytes = 0;
  uint64_t files = 0;
  uint64_t files_free = 0;
  bool readonly = false;
};
struct PressureStats {
  std::string_view resource;
  double some_seconds = 0;
  std::optional<double> full_seconds;
};
struct CgroupMemoryStats {
  uint64_t current_bytes = 0;
  int64_t max_bytes = 0;
  int64_t high_bytes = 0;
  uint64_t low_events = 0;
  uint64_t high_events = 0;
  uint64_t max_events = 0;
  uint64_t oom_events = 0;
  uint64_t oom_kill_events = 0;
};
struct CgroupCpuStats {
  double usage_seconds = 0;
  double throttled_seconds = 0;
  double quota_cores = 0;
  uint64_t periods = 0;
  uint64_t throttled_periods = 0;
};
struct CgroupTaskStats {
  uint64_t current = 0;
  int64_t max = 0;
};
struct CgroupStats {
  std::string_view path;
  std::optional<CgroupMemoryStats> memory;
  std::optional<CgroupCpuStats> cpu;
  std::optional<CgroupTaskStats> tasks;
};
struct SystemStats {
  std::optional<ProcessStats> process;
  std::optional<ProcessIoStats> process_io;
  std::optional<FilesystemStats> filesystem;
  std::optional<CgroupStats> cgroup;
  std::span<const std::string_view> available;
  std::span<const std::string_view> unavailable;
};
struct HostStats {
  std::optional<HostCpuStats> cpu;
  std::optional<HostMemoryStats> memory;
  std::span<const NetworkInterfaceStats> network;
  std::optional<TcpStats> tcp;
  std::span<const DiskStats> disks;
  std::span<const PressureStats> pressure;
  std::span<const std::string_view> available;
  std::span<const std::string_view> unavailable;
};
struct ScrubStats {
  uint64_t passes = 0;
  uint64_t files = 0;
  uint64_t bytes = 0;
  uint64_t mismatches = 0;
  uint64_t errors = 0;
  uint64_t last_pass_end = 0;
};
struct InflightRequestStats {
  uint64_t started = 0;
  std::string_view kind;
  std::string_view transport;
  std::string_view phase;
  std::string_view tenant;
  std::string_view collection;
  std::string_view request_id;
  std::string_view operation;
  int32_t max_parallel = 0;
};
struct UncleanExitStats {
  uint64_t started = 0;
  uint64_t last_sample = 0;
  uint64_t resident_bytes = 0;
  uint64_t resident_peak_bytes = 0;
  int64_t cgroup_bytes = 0;
  int64_t cgroup_max_bytes = 0;
  uint64_t detected = 0;
  uint64_t untracked = 0;
  std::string_view cause;
  std::string_view detail;
  std::string_view version;
  std::span<const InflightRequestStats> requests;
  uint32_t pid = 0;
};
struct ObjectMergeStageStats {
  uint64_t limit_bytes = 0;
  uint64_t reserved_bytes = 0;
  uint64_t peak_reserved_bytes = 0;
  uint64_t staged = 0;
  uint64_t fallback_limit = 0;
  uint64_t fallback_busy = 0;
  uint64_t fallback_space = 0;
  uint64_t fallback_ram = 0;
  uint64_t failures = 0;
  uint64_t ranges = 0;
  uint64_t read_bytes = 0;
  uint64_t files = 0;
  uint64_t mismatches = 0;
  uint64_t busy_deferrals = 0;
  uint64_t cleanup_errors = 0;
};
struct S3ClientStats {
  std::string_view role; // storage or bucket_sync
  uint64_t requests = 0; // Logical S3 submissions including those rejected at submit. Excludes provider HTTP.
  uint64_t attempts = 0; // Transfer starts including failed connects. Curl internal replays count once.
  uint64_t retries = 0; // Extra starts, including throttling and authentication retries.
  uint64_t backoffs = 0; // Delays scheduled, even if cancelled.
  uint64_t ambiguous_begins = 0; // Multipart initiations that may have applied. Actual orphan count is unknown.
  uint64_t throttles = 0; // Recognized throttle replies including those past the retry deadline.
  uint64_t credential_fetches = 0; // Completed provider rounds including successful open.
  uint64_t credential_failures = 0; // Rounds with a fetch error or refused reply.
  uint64_t credential_unchanged = 0; // Repeated keys and expiry, or repeated withdrawn keys regardless of expiry.
  uint64_t credential_waiters = 0; // Requests currently waiting for credentials.
  // Whole seconds to the earlier clock's signing cutoff, 30 s before expiry. Zero when withdrawn or past cutoff.
  std::optional<uint64_t> credential_seconds; // Omitted for fixed keys.
  uint64_t credential_rejections = 0; // Rejected generations still current when the renewal worker notices.
  uint64_t auth_replays = 0; // Requests requeued for new credentials, even if never sent again.
  uint64_t request_errors = 0; // Requests completed with an exception, including cancellation.
  uint64_t unknown_writes = 0; // Conditional writes returned UNKNOWN before any caller proof.
};
struct StatsResponse {
  std::optional<StatsTotals> totals;
  std::span<const CollectionStats> collections;
  uint64_t multiterm_expansion_refills = 0;
  uint64_t uncorrected_words = 0;
  std::optional<MemoryStats> memory;
  std::optional<ServiceStats> service;
  std::optional<SystemStats> system;
  std::optional<HostStats> host;
  double duration_seconds = 0;
  std::optional<ScrubStats> scrub;
  std::optional<BucketSyncStatus> bucket_sync;
  std::optional<BucketCleanupStatus> bucket_cleanup;
  std::optional<uint64_t> object_retirement_dropped;
  std::optional<uint64_t> object_upload_tail_bytes;
  std::optional<uint64_t> object_upload_peak_tail_bytes;
  std::optional<uint64_t> object_upload_flight_bytes;
  std::optional<uint64_t> object_upload_peak_flight_bytes;
  std::optional<ObjectMergeStageStats> object_merge_stage;
  std::optional<S3ClientStats> s3; // Node scope only, while an S3 client is open.
  std::optional<uint64_t> object_retirement_pending; // Queued, held and in-flight direct writer retirements.
  std::optional<uint64_t> object_retirement_retrying; // Direct writer retirements on retry lists.
  std::optional<UncleanExitStats> unclean_exit;
};
struct CacheControlRequest {
  std::string_view collection;
  std::string_view tenant;
  std::optional<uint64_t> max_bytes;
  uint32_t dump_limit = 0;
  bool flush = false;
  bool reset_admission = false;
  bool reset_counters = false;
  bool dump = false;
  bool include_ghosts = false;
};
struct CacheValueDump {
  uint64_t seg_id = 0;
  uint64_t reader_version = 0;
  uint64_t reference_bytes = 0;
  std::string_view production_source;
  std::optional<uint32_t> raw_cardinality;
  double owed_us = 0;
  double debt_us = 0;
  double credited_us = 0;
  double production_us = 0;
  double absent_mean_us = 0;
  uint64_t absent_count = 0;
  double served_mean_us = 0;
  uint64_t served_count = 0;
  double recent_us = 0;
  uint64_t recent_epochs = 0;
  double work_us = 0;
  double residency_bytes = 0;
  double ranked_rate_us_per_epoch = 0;
  bool spoken_for = false;
  uint32_t space = 0;
  int32_t max_doc = 0;
  bool resident = false;
};
struct CacheEntryDump {
  std::span<const CacheValueDump> values;
  uint64_t key_hash = 0;
  uint64_t bytes = 0;
  uint64_t last_used_epoch = 0;
  uint64_t build_us = 0;
  std::string_view key_text;
  std::string_view scope;
  uint32_t key_bytes = 0;
  uint32_t segments_resident = 0;
  bool reader_value = false;
};
struct ShardCacheControl {                                      // needs QueryCacheStats,CacheEntryDump
  QueryCacheStats stats;
  uint64_t entries_resident = 0;
  uint64_t recent_work_epochs = 0;
  uint64_t last_refresh_epoch = 0;
  uint64_t current_epoch = 0;
  std::span<const CacheEntryDump> entries;
  uint32_t shard_id = 0;
};
struct CollectionCacheControl {                                 // needs ShardCacheControl
  std::string_view name;
  std::string_view tenant;
  std::span<const ShardCacheControl> shards;
  std::optional<Error> error;
};
struct CacheControlResponse { std::span<const CollectionCacheControl> collections; };

struct Vector { std::optional<ArrFloat> f32; };                  // needs ArrFloat
struct ArrArrStr { std::span<const ArrStr> v; };
struct ArrArrInt { std::span<const ArrInt> v; };
struct ArrArrFloat { std::span<const ArrFloat> v; };
struct ArrArrDouble { std::span<const ArrDouble> v; };
namespace KnnQuery_ {
struct Ivf { int32_t nprobe = 0; float min_scan_fraction = 0.0f; };
} // namespace KnnQuery_
struct KnnQuery {                                                // needs Vector
  using Ivf = luxir::api::KnnQuery_::Ivf;
  std::string_view field;
  std::optional<Vector> query;
  std::optional<Ivf> ivf;
  std::optional<float> similarity;
  int32_t k = 0;
  int32_t refine_candidates = 0;
  bool exact = false;
  std::string_view unit;
};
namespace SchemaDef_ {
namespace AppendOnly_ { enum class IdPolicy { REJECT_IDS = 0, DROP_IDS = 1 }; }
struct AppendOnly {
  using IdPolicy = luxir::api::SchemaDef_::AppendOnly_::IdPolicy;
  IdPolicy ids = IdPolicy::REJECT_IDS;
  bool enabled = false;
};
namespace IndexSort_ {
enum class Order { ASC = 0, DESC = 1, HILBERT = 2 };
enum class Missing { LAST = 0, FIRST = 1 };
struct Key {
  std::string_view field;
  Order order = Order::ASC;
  Missing missing = Missing::LAST;
};
} // namespace IndexSort_
struct IndexSort {
  using Order = luxir::api::SchemaDef_::IndexSort_::Order;
  using Missing = luxir::api::SchemaDef_::IndexSort_::Missing;
  using Key = luxir::api::SchemaDef_::IndexSort_::Key;
  std::span<const Key> keys;
};
} // namespace SchemaDef_
struct StoredResourceDef {
  using Codec = luxir::api::StoredResourceDef_::Codec;
  using Layout = luxir::api::StoredResourceDef_::Layout;
  std::optional<std::int64_t> min_file_bytes;                   // align 8
  std::optional<double> min_live_ratio;
  std::span<const std::string_view> includes;
  std::span<const std::string_view> excludes;
  std::optional<Codec> codec;                                   // align 4 (enum)
  std::optional<Layout> layout;
  std::optional<std::int32_t> zstd_level;                       // align 4
  std::optional<std::int32_t> chunk_size_bytes;
  std::optional<std::int32_t> max_docs_per_chunk;
  std::optional<std::int32_t> zstd_dictionary_bytes;
  std::optional<std::int32_t> max_files;
  std::optional<bool> zstd_dictionary;                          // align 1
  std::optional<bool> enabled;
  std::optional<bool> stored_copy;
};
struct MergePolicyDef {
  std::string_view name;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> params;
  std::optional<uint64_t> max_merged_segment_bytes;
  std::optional<uint64_t> max_merged_segment_docs;
  std::optional<uint64_t> idle_merge_after_ms;
  std::optional<uint32_t> deletes_pct_allowed;
};
struct SegmentOverlayDef {
  std::string_view name;
  std::string_view kind;
  std::span<const std::string_view> fields;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> params;
  int32_t min_docs = 0;
};
struct SynonymRule {
  std::span<const std::string_view> from;
  std::span<const std::string_view> to;
  std::optional<double> weight = {};
};
struct SynonymEntry {
  std::variant<std::monostate, std::string_view, ArrStr, SynonymRule> kind;
};
struct Synonyms {
  std::span<const SynonymEntry> entries;
};
struct SchemaDef {                                                // needs StoredResourceDef, MergePolicyDef, SegmentOverlayDef
  using IdMode = luxir::api::SchemaDef_::IdMode;
  using IndexSort = luxir::api::SchemaDef_::IndexSort;
  using AppendOnly = luxir::api::SchemaDef_::AppendOnly;
  map_view<std::string_view, ::hpp_proto::indirect_view<FieldDef>> fields;
  map_view<std::string_view, ::hpp_proto::indirect_view<FieldDef>> templates;
  std::optional<IndexSort> index_sort;
  map_view<std::string_view, StoredResourceDef> stored_resources;
  std::optional<IdMode> id_mode;                                // align 4 (enum)
  std::optional<MergePolicyDef> merge_policy;
  std::optional<AppendOnly> append_only;
  std::span<const SegmentOverlayDef> segment_overlays;
  map_view<std::string_view, Synonyms> synonyms = {};
};
struct ColVal { std::span<const Val> v; };                        // span<incomplete Val> OK
struct ColVector { std::span<const Vector> v; };
struct ArrVector { std::span<const Vector> v; };
struct SchemaResponse {
  std::string_view commit; std::optional<SchemaDef> schema; std::optional<ReplicaResult> replicas;
  std::span<const Warning> warnings;
  std::optional<BucketResult> bucket = {};
  std::optional<uint64_t> generation = {}; };  // needs SchemaDef
struct SchemaRequest {                                           // needs SchemaDef
  using Mode = luxir::api::SchemaRequest_::Mode;
  std::string_view collection;
  std::string_view tenant;
  std::optional<SchemaDef> schema;
  std::optional<ReplicaRequirement> wait_for_replicas;
  std::optional<uint64_t> wait_for_replicas_timeout_ms;
  bool wait_for_bucket = false;
  std::optional<uint64_t> wait_for_bucket_timeout_ms = {};
  Mode mode = Mode::SET;                                      // align 4 (enum)
  std::optional<uint64_t> expected_generation = {};
};
struct CreateCollectionRequest {
  std::string_view name; std::optional<SchemaDef> schema; std::string_view tenant;
  std::optional<ReplicaRequirement> wait_for_replicas; std::optional<uint64_t> wait_for_replicas_timeout_ms;
  bool wait_for_bucket = false; std::optional<uint64_t> wait_for_bucket_timeout_ms = {}; };
struct CreateCollectionResponse {
  std::string_view commit; std::string_view name; std::optional<ReplicaResult> replicas; std::optional<BucketResult> bucket = {}; };
struct RenameCollectionRequest { std::string_view from; std::string_view to; std::string_view tenant; };
struct RenameCollectionResponse { std::string_view from; std::string_view to; };
struct SwapCollectionsRequest { std::string_view a; std::string_view b; std::string_view tenant; };
struct SwapCollectionsResponse { std::string_view a; std::string_view b; };
struct SplitCollectionRequest {
  std::string_view from; std::span<const std::string_view> to; std::string_view tenant; std::string_view key;
  uint32_t parts = 0; };
struct SplitCollectionPart { uint64_t docs = 0; std::string_view name; uint32_t segments = 0; };
struct SplitCollectionResponse { std::string_view from; std::span<const SplitCollectionPart> parts; };
struct DeleteCollectionRequest { std::string_view name; std::string_view tenant; };
struct DeleteCollectionResponse { std::string_view name; };
struct ListCollectionsResponse { std::span<const std::string_view> collections; };
struct ListTenantsResponse { std::span<const std::string_view> tenants; };
struct MultiVector { std::span<const ArrVector> v; };
struct ArrVal { std::span<const Val> v; };                       // span<incomplete Val> OK

struct Column {                                                  // variant arms all complete above
  std::variant<std::monostate, ColStr, ColInt, ColFloat, ColDouble, ArrArrStr, ArrArrInt,
               ArrArrFloat, ArrArrDouble, ColVal, ColVector, MultiVector>
      kind;
};

struct BooleanQuery {                                            // span<incomplete Query> OK
  std::span<const Query> filter;
  std::span<const Query> required;
  std::span<const Query> optional;
  std::span<const Query> prohibited;
  int32_t min_match = 0;
};
struct Filter {
  ::hpp_proto::optional_indirect_view<Query> query;
  std::span<const std::string_view> except_ops;
};
struct Collapse {
  std::span<const std::string_view> field;
  Collapse_::MissingPolicy missing = Collapse_::MissingPolicy::EXPAND;
  std::span<const SortSpec> head_sort;
  std::span<const SortSpec> sort;
  bool get_count = false;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  std::string_view owner;
};
struct Diversify {
  std::span<const std::string_view> field;
  Collapse_::MissingPolicy missing = Collapse_::MissingPolicy::EXPAND;
  std::optional<int64_t> max_per_key;
  std::string_view owner;
};
struct MatchedQueries {
  std::span<const std::string_view> names;
  bool scores = false;
};
namespace Highlight_ {
enum class Format { TAGGED = 0, PARTS = 1 };
}
struct Highlight {
  using Format = Highlight_::Format;
  std::span<const std::string_view> fields;
  ::hpp_proto::optional_indirect_view<Query> query;
  std::optional<int32_t> max_fragments;
  std::optional<int32_t> fragment_size;
  std::optional<std::string_view> pre_tag;
  std::optional<std::string_view> post_tag;
  std::optional<bool> escape_html;
  Format format = Format::TAGGED;
};
namespace Pin_ {
enum class Ignore { NONE = 0, SELECTIONS = 1, FILTERS = 2 };
}
struct Pin {
  using Ignore = Pin_::Ignore;
  std::string_view id;
  std::optional<int64_t> at;
  Ignore ignore = Ignore::NONE;
};
struct TopDocs {                                                 // all indirect/span/opt-scalar
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> row_ops;
  ::hpp_proto::optional_indirect_view<Query> query;
  std::span<const Filter> filter;
  int64_t offset = 0;
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> count_limit;
  std::span<const std::string_view> fields;
  std::span<const SortSpec> sort;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  std::optional<float> min_score;
  int32_t batch_size = 0;
  ::hpp_proto::optional_indirect_view<Collapse> collapse;
  ::hpp_proto::optional_indirect_view<Diversify> diversify;
  DocFormat document_format = DocFormat::DEFAULT;                // align 4 (enum)
  bool get_scores = false;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> decorate;
  ::hpp_proto::optional_indirect_view<MatchedQueries> matched_queries;
  ::hpp_proto::optional_indirect_view<Highlight> highlight;
  std::span<const Pin> pins;
  std::optional<bool> explain_pins;
};
struct Fusion {                                                  // needs TopDocs, RrfFusion, LinearFusion
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> row_ops;
  map_view<std::string_view, TopDocs> sources;
  std::span<const Filter> filter;
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> count_limit;
  int64_t offset = 0;
  std::span<const std::string_view> fields;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  map_view<std::string_view, double> weights;
  ::hpp_proto::optional_indirect_view<Collapse> collapse;
  std::variant<std::monostate, RrfFusion, LinearFusion> method;  // align 4
  int32_t batch_size = 0;
  DocFormat document_format = DocFormat::DEFAULT;                // align 4 (enum)
  bool get_scores = false;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> decorate;
  ::hpp_proto::optional_indirect_view<MatchedQueries> matched_queries;
  ::hpp_proto::optional_indirect_view<Highlight> highlight;
  bool explain_sources = false;
};
struct Domain {
  std::optional<std::string_view> replay;
  std::optional<std::string_view> to;
  ::hpp_proto::optional_indirect_view<Query> query;
  std::span<const Query> filter;
  std::optional<bool> apply_parent_filters;
};
struct ExprOp {
  std::string_view expr;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> vars;
};
struct TermFilter {
  std::string_view prefix;
  std::string_view regex;
  std::string_view exclude_regex;
  ::hpp_proto::optional_indirect_view<Val> include;
  ::hpp_proto::optional_indirect_view<Val> exclude;
  uint32_t partition = 0;
  uint32_t num_partitions = 0;
};

struct FieldFacet {
  std::optional<FieldFacet_::CountUnit> count_unit;
  ::hpp_proto::optional_indirect_view<Collapse> count_distinct;
  std::string_view field;
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> mincount;
  std::span<const SortSpec> sort;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  ::hpp_proto::optional_indirect_view<Val> selected;
  std::optional<TermFilter> term_filter;
  ::hpp_proto::optional_indirect_view<Val> after;
  SelectionMode selection_mode = SelectionMode::ANY;
  bool missing = false;
  bool sum_other_counts = false;
};
struct QueryBucket {
  std::string_view name;
  ::hpp_proto::optional_indirect_view<Query> query;
};
struct QueryFacet {
  ::hpp_proto::optional_indirect_view<Collapse> count_distinct;
  std::optional<FieldFacet_::CountUnit> count_unit;
  std::span<const QueryBucket> buckets;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  ::hpp_proto::optional_indirect_view<Val> selected;
  SelectionMode selection_mode = SelectionMode::ANY;
};
struct SearchRequest {
  std::string_view request_id;
  std::string_view collection;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  uint64_t freshness_ms = 0;
  std::string_view time_zone;
  ResponseFormat response_format = ResponseFormat::ENVELOPE;
  bool profile = false;
  std::int32_t max_parallel = 0;
  std::string_view min_commit;
  std::optional<uint64_t> min_commit_timeout_ms;
  uint64_t flags = 0;
  uint64_t flags_set = 0;
  // JSON parsing metadata, absent from the wire schema and canonical JSON.
  // Only a root TopDocs shorthand creates this implicit q; an explicit op
  // named q (including one modified by a URL overlay) keeps its wrapper.
  bool json_shorthand = false;
};
struct Map { map_view<std::string_view, ::hpp_proto::indirect_view<Val>> fields; };
struct GroupComponent {
  std::variant<std::monostate, google::protobuf::NullValue, std::string_view, std::int64_t, bool, double> value;
  GroupComponent_::Type type = GroupComponent_::Type::STRING;
};
struct GroupKey {
  std::span<const GroupComponent> component;
  std::optional<uint64_t> singleton;
};
struct GroupTable {
  std::span<const GroupKey> keys;
  std::span<const int64_t> counts;
  std::span<const ArrVal> ranks;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> ops;
};
namespace PinResult_ {
enum class DropReason { NONE = 0, UNAVAILABLE = 1, FILTER = 2, SELECTION = 3, GROUP = 4 };
}
struct PinResult {
  using DropReason = PinResult_::DropReason;
  std::string_view id;
  std::optional<int64_t> at;
  DropReason dropped = DropReason::NONE;
  std::optional<int64_t> reserved;
};
struct DocList {                                                // needs Column (map by value)
  std::optional<std::int64_t> found;
  std::optional<std::int64_t> found_pinned;
  std::span<const PinResult> pins;
  std::optional<std::int64_t> found_docs;
  std::optional<std::int64_t> found_groups;
  std::optional<std::int64_t> found_complete;
  ::hpp_proto::optional_indirect_view<GroupTable> groups;
  map_view<std::string_view, Column> columns;
  // Per-document field maps: docs[i] holds document i's fields not in
  // columns (row_count entries when present).  See the .proto contract.
  std::span<const Map> docs;
  int64_t offset = 0;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> ops;
  int32_t row_count = 0;                                       // align 4
  bool more = false;
  bool found_gte = false;
  bool found_estimated = false;
};
struct FacetResult {                                           // needs Column (optional)
  std::optional<Column> bucket_ids;
  std::span<const std::int64_t> counts;
  std::optional<std::int64_t> missing;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> ops;
  int64_t offset = 0;
  std::optional<std::int64_t> sum_other_counts;
  ::hpp_proto::optional_indirect_view<Val> next_after;
};
struct Val {                                                   // needs Map,ArrVal,Arr*,Vector,ArrVector,DocList,FacetResult
  std::variant<std::monostate, google::protobuf::NullValue, std::string_view, std::int64_t,
               double, float, bool, ::hpp_proto::bytes_view, Map, ArrVal, ArrStr, ArrInt,
               ArrFloat, ArrDouble, ArrBin, Vector, ArrVector, DocList, FacetResult>
      kind;
  // Named accessors for the common result arms. The variant `kind` is itself a fine public
  // surface for everything else (std::get_if<T>(&kind) / std::holds_alternative<T>(kind)).
  const DocList *docList() const { return std::get_if<DocList>(&kind); }
  const FacetResult *facetResult() const { return std::get_if<FacetResult>(&kind); }
  bool isNull() const {
    return std::holds_alternative<std::monostate>(kind) ||
           std::holds_alternative<google::protobuf::NullValue>(kind);
  }
  std::int64_t asInt() const { return std::get<std::int64_t>(kind); }
  double asDouble() const { return std::get<double>(kind); }
  float asFloat() const { return std::get<float>(kind); }
  bool asBool() const { return std::get<bool>(kind); }
  std::string_view asString() const { return std::get<std::string_view>(kind); }
};
struct RangeFacet {                                             // needs Val,CalendarGap
  ::hpp_proto::optional_indirect_view<Collapse> count_distinct;
  std::optional<FieldFacet_::CountUnit> count_unit;
  std::variant<std::monostate, Val, CalendarGap> gap_kind;
  std::string_view field;
  ::hpp_proto::optional_indirect_view<Val> start;
  ::hpp_proto::optional_indirect_view<Val> end;
  std::optional<std::int64_t> mincount;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  std::string_view time_zone;
  ::hpp_proto::optional_indirect_view<Val> selected;
  ::hpp_proto::optional_indirect_view<Val> origin;
  SelectionMode selection_mode = SelectionMode::ANY;
  RangeFacet_::Bounds bounds = RangeFacet_::Bounds::EXPLICIT;
  bool missing = false;
};
struct CompositeSource {                                        // needs Val,CalendarGap
  using SortDir = luxir::api::SortSpec_::SortDir;
  std::variant<std::monostate, Val, CalendarGap> gap_kind;
  std::string_view field;
  ::hpp_proto::optional_indirect_view<Val> origin;
  std::string_view time_zone;
  SortDir order = SortDir::UNKNOWN;
  bool missing_bucket = false;
};
struct CompositeFacet {
  std::optional<FieldFacet_::CountUnit> count_unit;
  std::span<const CompositeSource> sources;
  std::optional<std::int64_t> limit;
  std::optional<std::int64_t> mincount;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
  std::span<const Val> after;
};
struct PluginOp {
  std::string_view name;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> params;
  map_view<std::string_view, ::hpp_proto::indirect_view<SearchOp>> ops;
};
struct SearchOp {                                               // needs TopDocs,Fusion,FieldFacet,RangeFacet,QueryFacet,CompositeFacet,ExprOp,PluginOp,Domain
  std::variant<std::monostate, TopDocs, Fusion, FieldFacet, RangeFacet, QueryFacet, CompositeFacet, ExprOp, PluginOp> kind;
  std::optional<Domain> domain;
  uint64_t flags = 0;
  uint64_t flags_set = 0;
};
struct Warning { std::string_view code; std::string_view message; };
struct ExecutionProfilePiece {
  std::string_view kind;
  std::string_view strategy;
  std::span<const std::string_view> details;
  std::optional<std::int64_t> cardinality;
  std::optional<std::int64_t> domain_size;
  std::int64_t thread_id = 0;
  std::uint64_t elapsed_us = 0;
  std::int32_t segment = 0;
  std::int32_t max_doc = 0;
};
struct ExecutionProfileOp {
  std::string_view name;
  std::span<const ExecutionProfilePiece> pieces;
};
struct ExecutionProfile {
  std::span<const ExecutionProfileOp> ops;
  uint64_t heap_bytes = 0;
  uint64_t heap_peak_bytes = 0;
  uint64_t pinned_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t read_rounds = 0;
  uint64_t read_ranges = 0;
  uint64_t read_bytes = 0;
  uint64_t source_requests = 0;
  uint64_t source_bytes = 0;
  std::string_view pin_protection;
};
struct SearchResponse {
  std::string_view commit;
  std::string_view request_id;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> ops;
  std::optional<Error> error;
  std::span<const Warning> warnings;
  std::optional<ExecutionProfile> profile;
  std::uint64_t took_us = 0;
  bool more = false;
};
struct Match {
  using Operator = luxir::api::Match_::Operator;
  std::string_view field;
  std::string_view analyzer;
  ::hpp_proto::optional_indirect_view<Val> val;
  std::optional<std::string_view> fuzziness;
  Operator operator_ = Operator::OPERATOR_UNSPECIFIED;
  int32_t min_match = 0;
  bool case_insensitive = false;
  std::optional<std::int32_t> prefix_length;
  std::optional<std::int32_t> max_expansions;
  std::optional<FuzzyRewrite> fuzzy_rewrite;
  std::optional<bool> transpositions;
};
struct AnyOfQuery {
  std::string_view field;
  ::hpp_proto::optional_indirect_view<Val> values;
};
struct PluginQuery {
  std::string_view name;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> params;
};
struct SparseQuery {
  std::string_view field;
  map_view<std::string_view, float> query;
  std::span<const uint32_t> indices;
  std::span<const float> values;
};
struct RankFeatureSaturation {
  std::optional<float> pivot;
};
struct RankFeatureLog {
  float scaling_factor = 0;
};
struct RankFeatureSigmoid {
  float pivot = 0;
  float exponent = 0;
};
struct RankFeatureQuery {
  std::string_view field;
  std::string_view dimension;
  std::variant<std::monostate, RankFeatureSaturation, RankFeatureLog, RankFeatureSigmoid> function;
};
struct ConstantScoreQuery {
  ::hpp_proto::optional_indirect_view<Query> query;
  std::optional<float> score;
};
struct ToParentQuery {
  std::string_view path;
  ::hpp_proto::optional_indirect_view<Query> query;
  std::string_view score;
  std::optional<int32_t> min_children;
  std::optional<int32_t> max_children;
};
struct BoostQuery {
  ::hpp_proto::optional_indirect_view<Query> query;
  std::optional<float> boost;
};
struct RescoreQuery {
  ::hpp_proto::optional_indirect_view<Query> query;
  std::string_view expr;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> vars;
  std::optional<float> min_score;
};
struct Qualifier {
  std::span<const WeightedField> fields;
  bool filter = false;
};
struct TypoLengths { std::span<const int32_t> v; };
struct Typos {
  std::optional<TypoLengths> lengths;
  bool off = false;
  std::optional<ArrStr> no_edits = {};
  std::optional<ArrStr> no_edit_words = {};
};
struct Proximity {
  bool off = false;
  std::optional<float> weight = {};
  std::optional<float> start = {};
  std::optional<float> whole = {};
  std::optional<bool> missing = {};
};
struct FieldProximity {
  bool off = false;
  std::optional<float> factor = {};
  std::optional<float> start = {};
  std::optional<float> whole = {};
  std::optional<bool> completions = {};

  bool operator==(const FieldProximity&) const = default;
};
struct SimpleField {
  std::string_view field;
  std::optional<float> weight;
  std::optional<FieldProximity> proximity = {};
  std::optional<Typos> typos = {};
  std::optional<bool> spacing = {};
};
struct SimpleQuery {                                           // needs Qualifier,Typos
  using Operator = luxir::api::Match_::Operator;
  std::string_view q;
  std::span<const SimpleField> fields;
  map_view<std::string_view, Qualifier> qualifiers;
  std::string_view analyzer;
  std::optional<Typos> typos;
  std::optional<Proximity> proximity = {};
  Operator operator_ = Operator::OPERATOR_UNSPECIFIED;
  int32_t min_match = 0;
  std::optional<bool> spacing = {};
  std::optional<ArrStr> optional_between = {};
};
struct Popularity {
  std::string_view field;
  double reference = 0;
  std::optional<double> strength;
};
struct Recency {
  std::string_view field;
  std::string_view half_life;
  std::optional<double> strength;
};
namespace InstantPrefix_ {
enum class CaretTypos : std::int32_t { ALL = 0, WHOLE = 1, NONE = 2 };
}
struct PrefixLengthWeight {
  std::variant<std::monostate, double, bool> kind;
};
struct InstantPrefix {
  using CaretTypos = InstantPrefix_::CaretTypos;
  bool off = false;
  std::optional<CaretTypos> typos = {};
  std::optional<PrefixLengthWeight> length_weight = {};
};
struct InstantField {
  std::string_view field;
  std::optional<float> weight;
  std::optional<InstantPrefix> prefix = {};
  std::optional<FieldProximity> proximity = {};
  std::optional<Typos> typos = {};
  std::optional<bool> spacing = {};
  std::optional<bool> synonyms = {};
};
struct RelaxThreshold {
  std::variant<std::monostate, int64_t, bool> kind;
};
struct Relax {
  using Drop = Relax_::Drop;
  std::optional<RelaxThreshold> typos_below;
  std::optional<RelaxThreshold> missing_below;
  std::optional<int32_t> max_missing;
  std::optional<Drop> drop;
  bool off = false;
};
struct InstantFactors {
  std::optional<double> typos;
  std::optional<double> spacing;
  std::optional<double> missing;
  std::optional<double> whole_word;
  std::optional<double> synonyms = {};
};
struct InstantQuery {                                          // needs Qualifier,Typos,Relax,InstantPrefix
  using Operator = luxir::api::Match_::Operator;
  std::string_view q;
  std::span<const InstantField> fields;
  std::string_view analyzer;
  map_view<std::string_view, Qualifier> qualifiers;
  std::span<const Popularity> popularity;
  std::span<const Recency> recency;
  std::optional<Relax> relax;
  std::optional<Typos> typos;
  std::optional<float> tie;
  std::optional<int32_t> caret = {};
  std::optional<InstantPrefix> prefix = {};
  std::optional<Proximity> proximity = {};
  Operator operator_ = Operator::OPERATOR_UNSPECIFIED;
  std::optional<bool> spacing = {};
  std::optional<InstantFactors> factors = {};
  std::optional<ArrStr> optional_between = {};
  std::optional<Synonyms> synonyms = {};
};
struct RangeQuery {                                            // needs Val
  using Relation = luxir::api::RangeQuery_::Relation;
  std::string_view field;
  ::hpp_proto::optional_indirect_view<Val> gte;
  ::hpp_proto::optional_indirect_view<Val> gt;
  ::hpp_proto::optional_indirect_view<Val> lte;
  ::hpp_proto::optional_indirect_view<Val> lt;
  Relation relation = Relation::INTERSECTS;
};
struct GeoBoxQuery {
  std::string_view field;
  double min_lat = 0.0;
  double max_lat = 0.0;
  double min_lon = 0.0;
  double max_lon = 0.0;
};
struct GeoDistanceQuery {
  std::string_view field;
  double lat = 0.0;
  double lon = 0.0;
  double radius_meters = 0.0;
};
struct WeightedField {
  std::string_view field;
  std::optional<float> weight;
};
struct PhraseOptions {
  int32_t slop = 0;
};
struct MultiMatchQuery {
  using Operator = luxir::api::Match_::Operator;
  using Mode = luxir::api::MultiMatchQuery_::Mode;
  std::string_view text;
  std::span<const WeightedField> fields;
  Mode mode = Mode::COMBINED;
  Operator operator_ = Operator::OPERATOR_UNSPECIFIED;
  int32_t min_match = 0;
  std::optional<float> tie;
  std::optional<PhraseOptions> phrase;
};
struct DisMaxQuery {                                             // span<incomplete Query> OK
  std::span<const Query> queries;
  std::optional<float> tie;
};
struct GeoLatLon {
  double lat = 0.0;
  double lon = 0.0;
};
struct GeoRing { std::span<const GeoLatLon> points; };          // needs GeoLatLon
struct GeoPolygon {                                            // needs GeoLatLon,GeoRing
  std::span<const GeoLatLon> points;
  std::span<const GeoRing> holes;
};
struct GeoPolygonQuery {                                       // needs GeoPolygon
  std::string_view field;
  std::span<const GeoPolygon> polygons;
};
struct ExprQuery {                                             // map value indirect: Val may be incomplete, but is complete here anyway
  std::string_view q;
  map_view<std::string_view, ::hpp_proto::indirect_view<Val>> vars;
};
struct Query {                                                 // needs Match,AnyOfQuery,BooleanQuery,Exists,Phrase,Knn,ConstantScore,Prefix,Fuzzy,Simple,Range,Expr,GeoBox,GeoDistance,GeoPolygon,Boost,Rescore
  std::optional<std::string_view> name;
  std::variant<std::monostate, Match, BooleanQuery, bool, ExistsQuery, PhraseQuery, KnnQuery,
               ConstantScoreQuery, PrefixQuery, FuzzyQuery, SimpleQuery, RangeQuery, ExprQuery,
               GeoBoxQuery, GeoDistanceQuery, BoostQuery, RescoreQuery, WildcardQuery, RegexQuery,
               AnyOfQuery, MultiMatchQuery, GeoPolygonQuery, DisMaxQuery, PluginQuery, ToParentQuery, SparseQuery,
               RankFeatureQuery, MatchPhrasePrefixQuery, InstantQuery>
      kind;
};
struct PatchOp {
  using Op = luxir::api::PatchOp_::Op;
  std::string_view path;
  ::hpp_proto::optional_indirect_view<Val> value;
  Op op = Op::SET;                                              // align 4 (enum)
};
struct PatchCondition {
  using Op = luxir::api::PatchCondition_::Op;
  std::string_view path;
  ::hpp_proto::optional_indirect_view<Val> value;
  ::hpp_proto::optional_indirect_view<Val> missing;
  Op op = Op::EQ;                                               // align 4 (enum)
};
struct Patch {                                                  // needs Map
  using Exists = luxir::api::Patch_::Exists;
  std::string_view id;
  std::span<const PatchOp> ops;
  std::span<const PatchCondition> when;
  std::optional<uint64_t> if_version;
  std::optional<Map> upsert_doc;
  Exists exists = Exists::ANY;                                  // align 4 (enum)
  bool upsert = false;
  bool delete_doc = false;
};
struct UpdateRequest {                                         // needs CommitParams
  std::string_view request_id;
  std::string_view collection;
  std::span<const Map> docs;
  std::span<const std::string_view> delete_ids;
  std::optional<CommitParams> commit;
  // Input doc key -> schema field for this request's docs ("" target = drop the key).
  map_view<std::string_view, std::string_view> field_map;
  // Source includes/excludes for this request's docs, replacing the collection's.
  std::span<const std::string_view> source_includes;
  std::span<const std::string_view> source_excludes;
  std::span<const Patch> patches;
  // Checked by a plugin before admission (LuxirNode::checkWriterPrecondition).
  std::string_view writer_precondition;
  bool all_or_none = false;
  bool return_ids = false;
  bool drop_unmapped = false;
};
struct GetRequest {
  std::string_view request_id;
  std::string_view collection;
  std::span<const std::string_view> ids;
  std::span<const std::string_view> fields;
  std::string_view min_commit;
  std::optional<uint64_t> min_commit_timeout_ms;
};
struct DeleteRequest {                                         // needs CommitParams
  std::string_view request_id;
  std::string_view collection;
  std::span<const std::string_view> ids;
  std::optional<CommitParams> commit;
};

// ===================== trivial-destructibility checks =====================
#define LUXIR_TD(M) static_assert(std::is_trivially_destructible_v<M>);
LUXIR_TD(SearchRequest) LUXIR_TD(SearchOp) LUXIR_TD(ExprOp) LUXIR_TD(TopDocs)
LUXIR_TD(Diversify) LUXIR_TD(Collapse) LUXIR_TD(GroupComponent) LUXIR_TD(GroupKey) LUXIR_TD(GroupTable)
LUXIR_TD(Fusion) LUXIR_TD(RrfFusion) LUXIR_TD(LinearFusion) LUXIR_TD(SourceNormalization) LUXIR_TD(SortSpec) LUXIR_TD(Query)
LUXIR_TD(ExistsQuery)
LUXIR_TD(ToParentQuery) LUXIR_TD(ConstantScoreQuery) LUXIR_TD(BoostQuery) LUXIR_TD(RescoreQuery) LUXIR_TD(KnnQuery) LUXIR_TD(Match) LUXIR_TD(AnyOfQuery) LUXIR_TD(Filter) LUXIR_TD(BooleanQuery)
LUXIR_TD(PrefixQuery) LUXIR_TD(WildcardQuery) LUXIR_TD(RegexQuery) LUXIR_TD(FuzzyQuery) LUXIR_TD(PhraseQuery) LUXIR_TD(SimpleQuery) LUXIR_TD(RangeQuery)
LUXIR_TD(GeoBoxQuery) LUXIR_TD(GeoDistanceQuery) LUXIR_TD(GeoLatLon) LUXIR_TD(GeoRing) LUXIR_TD(GeoPolygon) LUXIR_TD(GeoPolygonQuery) LUXIR_TD(ExprQuery) LUXIR_TD(WeightedField) LUXIR_TD(Qualifier) LUXIR_TD(Typos) LUXIR_TD(Relax) LUXIR_TD(PhraseOptions) LUXIR_TD(MultiMatchQuery) LUXIR_TD(DisMaxQuery) LUXIR_TD(PluginQuery) LUXIR_TD(PluginOp)
LUXIR_TD(SparseQuery) LUXIR_TD(RankFeatureQuery) LUXIR_TD(RankFeatureSaturation)
LUXIR_TD(RankFeatureLog) LUXIR_TD(RankFeatureSigmoid)
LUXIR_TD(MatchPhrasePrefixQuery) LUXIR_TD(InstantQuery) LUXIR_TD(InstantField) LUXIR_TD(Popularity) LUXIR_TD(Recency)
LUXIR_TD(Warning) LUXIR_TD(Error) LUXIR_TD(ExecutionProfile) LUXIR_TD(ExecutionProfileOp)
LUXIR_TD(ExecutionProfilePiece) LUXIR_TD(TermFilter) LUXIR_TD(FieldFacet) LUXIR_TD(CalendarGap) LUXIR_TD(RangeFacet)
LUXIR_TD(QueryBucket) LUXIR_TD(QueryFacet)
LUXIR_TD(Domain) LUXIR_TD(SearchResponse) LUXIR_TD(DocList) LUXIR_TD(FacetResult)
LUXIR_TD(CollectionCommit) LUXIR_TD(ReplicaResult) LUXIR_TD(BucketResult) LUXIR_TD(CommitParams) LUXIR_TD(UpdateRequest) LUXIR_TD(GetRequest) LUXIR_TD(DeleteRequest) LUXIR_TD(UpdateResponse) LUXIR_TD(Map)
LUXIR_TD(Val) LUXIR_TD(ArrVal) LUXIR_TD(ArrStr) LUXIR_TD(ArrInt) LUXIR_TD(ArrFloat)
LUXIR_TD(ArrDouble) LUXIR_TD(ArrBin) LUXIR_TD(ArrArrStr) LUXIR_TD(ArrArrInt) LUXIR_TD(ArrArrFloat)
LUXIR_TD(ArrArrDouble) LUXIR_TD(Vector) LUXIR_TD(ArrVector)
LUXIR_TD(ColStr) LUXIR_TD(Column) LUXIR_TD(ColVal) LUXIR_TD(ColVector) LUXIR_TD(MultiVector) LUXIR_TD(ColInt)
LUXIR_TD(ColFloat) LUXIR_TD(ColDouble)
LUXIR_TD(AnalyzerComponent) LUXIR_TD(AnalyzerDef) LUXIR_TD(FieldDef) LUXIR_TD(MergePolicyDef) LUXIR_TD(SegmentOverlayDef) LUXIR_TD(SchemaDef)
LUXIR_TD(FieldVariants) LUXIR_TD(FieldDefaults) LUXIR_TD(NormalizerDef) LUXIR_TD(StoredResourceDef)
LUXIR_TD(VectorAnnDef) LUXIR_TD(VectorAnnDef_::RaBitQ) LUXIR_TD(VectorAnnDef_::Pq)
LUXIR_TD(SchemaRequest) LUXIR_TD(SchemaResponse) LUXIR_TD(UpdateResponse_::DocError)
LUXIR_TD(KnnQuery_::Ivf) LUXIR_TD(Patch) LUXIR_TD(PatchOp) LUXIR_TD(PatchCondition) LUXIR_TD(PatchResult)
LUXIR_TD(SchemaDef_::IndexSort) LUXIR_TD(SchemaDef_::IndexSort_::Key) LUXIR_TD(SchemaDef_::AppendOnly)
LUXIR_TD(CreateCollectionRequest) LUXIR_TD(CreateCollectionResponse)
LUXIR_TD(RenameCollectionRequest) LUXIR_TD(RenameCollectionResponse) LUXIR_TD(SwapCollectionsRequest) LUXIR_TD(SwapCollectionsResponse)
LUXIR_TD(SplitCollectionRequest) LUXIR_TD(SplitCollectionPart) LUXIR_TD(SplitCollectionResponse)
LUXIR_TD(DeleteCollectionRequest) LUXIR_TD(DeleteCollectionResponse) LUXIR_TD(ListCollectionsResponse)
LUXIR_TD(ReplicationStatus) LUXIR_TD(ReplicationCollectionStatus) LUXIR_TD(FollowerStatus) LUXIR_TD(StatsRequest) LUXIR_TD(StatsResponse) LUXIR_TD(OutcomeStats) LUXIR_TD(CollectionActivityStats) LUXIR_TD(StatsTotals) LUXIR_TD(CollectionStats)
LUXIR_TD(S3ClientStats)
LUXIR_TD(ShardStats) LUXIR_TD(IndexStats) LUXIR_TD(IndexLockStats) LUXIR_TD(CommitPhaseStats) LUXIR_TD(DeleteLookupStats) LUXIR_TD(SnapshotFreshnessStats) LUXIR_TD(SegmentStats) LUXIR_TD(ColumnZoneStats) LUXIR_TD(FieldBytesStats) LUXIR_TD(RowSpaceStats) LUXIR_TD(AuxStats)
LUXIR_TD(RangeCacheStats) LUXIR_TD(QueryCacheStats) LUXIR_TD(StorageRamStats) LUXIR_TD(IndexRamStats) LUXIR_TD(ArenaStats)
LUXIR_TD(JemallocStats) LUXIR_TD(FieldMetadataStats) LUXIR_TD(FuzzyTablesStats) LUXIR_TD(SegmentTableStats) LUXIR_TD(MemoryPressureStats) LUXIR_TD(MemoryStats) LUXIR_TD(ScrubStats) LUXIR_TD(InflightRequestStats) LUXIR_TD(UncleanExitStats)
LUXIR_TD(HistogramStats) LUXIR_TD(ActivityStats) LUXIR_TD(TransportStats) LUXIR_TD(UpdateAdmissionStats) LUXIR_TD(ServiceStats) LUXIR_TD(HostStats) LUXIR_TD(SystemStats) LUXIR_TD(ProcessIoStats) LUXIR_TD(ProcessStats) LUXIR_TD(CpuTimes) LUXIR_TD(HostCpuStats) LUXIR_TD(HostMemoryStats) LUXIR_TD(NetworkInterfaceStats) LUXIR_TD(TcpStats) LUXIR_TD(DiskStats) LUXIR_TD(FilesystemStats) LUXIR_TD(PressureStats) LUXIR_TD(CgroupStats) LUXIR_TD(CgroupMemoryStats) LUXIR_TD(CgroupCpuStats) LUXIR_TD(CgroupTaskStats)
LUXIR_TD(CacheControlRequest) LUXIR_TD(CacheControlResponse) LUXIR_TD(CacheEntryDump) LUXIR_TD(CacheValueDump)
LUXIR_TD(ShardCacheControl) LUXIR_TD(CollectionCacheControl)
LUXIR_TD(AllReplicas) LUXIR_TD(ReplicaRequirement) LUXIR_TD(ReplicationCatalog) LUXIR_TD(ReplicationCatalogEntry) LUXIR_TD(ReplicationTenant) LUXIR_TD(ReplicationInstalled)
#undef LUXIR_TD

// ===================== out-of-line codec entry-point declarations =====================
// decode() uses hpp_proto::padded_input. Callers must pass a payload-only span
// with 16 readable bytes past data.end(), and the first one must be zero.
#define LUXIR_ENTRY(M)                                                                      \
  bool decode(M &, std::span<const std::byte> data, std::pmr::memory_resource &arena);      \
  bool encode(const M &, std::vector<std::byte> &out);                                      \
  bool write_json(const M &, std::string &out);                                             \
  bool read_json(M &, std::string_view json, std::pmr::memory_resource &arena,              \
                 std::string *error = nullptr);                                              \
  bool merge_json(M &, std::string_view json, std::pmr::memory_resource &arena,             \
                  std::string *error = nullptr);
LUXIR_ENTRY(SearchRequest) LUXIR_ENTRY(SearchOp) LUXIR_ENTRY(ExprOp)
LUXIR_ENTRY(Diversify) LUXIR_ENTRY(Collapse) LUXIR_ENTRY(GroupComponent)
LUXIR_ENTRY(GroupKey) LUXIR_ENTRY(GroupTable)
LUXIR_ENTRY(TopDocs) LUXIR_ENTRY(Fusion) LUXIR_ENTRY(RrfFusion) LUXIR_ENTRY(LinearFusion) LUXIR_ENTRY(SourceNormalization) LUXIR_ENTRY(SortSpec)
LUXIR_ENTRY(Query) LUXIR_ENTRY(ExistsQuery) LUXIR_ENTRY(ToParentQuery) LUXIR_ENTRY(ConstantScoreQuery) LUXIR_ENTRY(BoostQuery) LUXIR_ENTRY(RescoreQuery)
LUXIR_ENTRY(KnnQuery) LUXIR_ENTRY(Match) LUXIR_ENTRY(AnyOfQuery) LUXIR_ENTRY(Filter) LUXIR_ENTRY(BooleanQuery)
LUXIR_ENTRY(PrefixQuery) LUXIR_ENTRY(WildcardQuery) LUXIR_ENTRY(RegexQuery) LUXIR_ENTRY(FuzzyQuery) LUXIR_ENTRY(PhraseQuery) LUXIR_ENTRY(SimpleQuery)
LUXIR_ENTRY(RangeQuery) LUXIR_ENTRY(GeoBoxQuery) LUXIR_ENTRY(GeoDistanceQuery) LUXIR_ENTRY(GeoPolygonQuery) LUXIR_ENTRY(ExprQuery)
LUXIR_ENTRY(WeightedField) LUXIR_ENTRY(Qualifier) LUXIR_ENTRY(Typos) LUXIR_ENTRY(Relax) LUXIR_ENTRY(PhraseOptions) LUXIR_ENTRY(MultiMatchQuery) LUXIR_ENTRY(DisMaxQuery) LUXIR_ENTRY(PluginQuery) LUXIR_ENTRY(PluginOp)
LUXIR_ENTRY(SparseQuery) LUXIR_ENTRY(RankFeatureQuery) LUXIR_ENTRY(RankFeatureSaturation)
LUXIR_ENTRY(RankFeatureLog) LUXIR_ENTRY(RankFeatureSigmoid)
LUXIR_ENTRY(MatchPhrasePrefixQuery) LUXIR_ENTRY(InstantQuery) LUXIR_ENTRY(InstantField) LUXIR_ENTRY(Popularity) LUXIR_ENTRY(Recency)
LUXIR_ENTRY(Warning) LUXIR_ENTRY(Error) LUXIR_ENTRY(ExecutionProfile) LUXIR_ENTRY(ExecutionProfileOp)
LUXIR_ENTRY(ExecutionProfilePiece) LUXIR_ENTRY(TermFilter) LUXIR_ENTRY(FieldFacet)
LUXIR_ENTRY(CalendarGap) LUXIR_ENTRY(RangeFacet) LUXIR_ENTRY(QueryBucket) LUXIR_ENTRY(QueryFacet)
LUXIR_ENTRY(Domain) LUXIR_ENTRY(SearchResponse) LUXIR_ENTRY(DocList)
LUXIR_ENTRY(FacetResult) LUXIR_ENTRY(CollectionCommit) LUXIR_ENTRY(ReplicaResult) LUXIR_ENTRY(BucketResult) LUXIR_ENTRY(CommitParams) LUXIR_ENTRY(UpdateRequest) LUXIR_ENTRY(GetRequest) LUXIR_ENTRY(DeleteRequest)
LUXIR_ENTRY(UpdateResponse) LUXIR_ENTRY(Map)
LUXIR_ENTRY(Val) LUXIR_ENTRY(ArrVal) LUXIR_ENTRY(ArrStr) LUXIR_ENTRY(ArrInt) LUXIR_ENTRY(ArrFloat)
LUXIR_ENTRY(ArrDouble) LUXIR_ENTRY(ArrBin) LUXIR_ENTRY(ArrArrStr) LUXIR_ENTRY(ArrArrInt)
LUXIR_ENTRY(ArrArrFloat) LUXIR_ENTRY(ArrArrDouble) LUXIR_ENTRY(Vector)
LUXIR_ENTRY(ArrVector) LUXIR_ENTRY(ColStr) LUXIR_ENTRY(Column)
LUXIR_ENTRY(ColVal) LUXIR_ENTRY(ColVector) LUXIR_ENTRY(MultiVector) LUXIR_ENTRY(ColInt) LUXIR_ENTRY(ColFloat)
LUXIR_ENTRY(ColDouble) LUXIR_ENTRY(AnalyzerComponent) LUXIR_ENTRY(AnalyzerDef) LUXIR_ENTRY(FieldDef)
LUXIR_ENTRY(FieldVariants) LUXIR_ENTRY(FieldDefaults) LUXIR_ENTRY(NormalizerDef) LUXIR_ENTRY(StoredResourceDef)
LUXIR_ENTRY(VectorAnnDef)
LUXIR_ENTRY(MergePolicyDef) LUXIR_ENTRY(SegmentOverlayDef) LUXIR_ENTRY(SchemaDef) LUXIR_ENTRY(SchemaRequest) LUXIR_ENTRY(SchemaResponse)
LUXIR_ENTRY(CreateCollectionRequest) LUXIR_ENTRY(CreateCollectionResponse)
LUXIR_ENTRY(RenameCollectionRequest) LUXIR_ENTRY(RenameCollectionResponse) LUXIR_ENTRY(SwapCollectionsRequest) LUXIR_ENTRY(SwapCollectionsResponse)
LUXIR_ENTRY(SplitCollectionRequest) LUXIR_ENTRY(SplitCollectionPart) LUXIR_ENTRY(SplitCollectionResponse)
LUXIR_ENTRY(DeleteCollectionRequest) LUXIR_ENTRY(DeleteCollectionResponse)
LUXIR_ENTRY(ListCollectionsResponse)
LUXIR_ENTRY(ListTenantsResponse)
LUXIR_ENTRY(ReplicationStatus) LUXIR_ENTRY(ReplicationCollectionStatus) LUXIR_ENTRY(FollowerStatus) LUXIR_ENTRY(StatsRequest) LUXIR_ENTRY(StatsResponse) LUXIR_ENTRY(OutcomeStats) LUXIR_ENTRY(CollectionActivityStats) LUXIR_ENTRY(StatsTotals)
LUXIR_ENTRY(S3ClientStats)
LUXIR_ENTRY(CollectionStats) LUXIR_ENTRY(ShardStats) LUXIR_ENTRY(IndexStats) LUXIR_ENTRY(SnapshotFreshnessStats)
LUXIR_ENTRY(IndexLockStats) LUXIR_ENTRY(CommitPhaseStats) LUXIR_ENTRY(DeleteLookupStats)
LUXIR_ENTRY(SegmentStats) LUXIR_ENTRY(ColumnZoneStats) LUXIR_ENTRY(FieldBytesStats) LUXIR_ENTRY(RowSpaceStats) LUXIR_ENTRY(AuxStats) LUXIR_ENTRY(RangeCacheStats) LUXIR_ENTRY(QueryCacheStats)
LUXIR_ENTRY(StorageRamStats) LUXIR_ENTRY(IndexRamStats) LUXIR_ENTRY(ArenaStats)
LUXIR_ENTRY(JemallocStats) LUXIR_ENTRY(FieldMetadataStats) LUXIR_ENTRY(FuzzyTablesStats) LUXIR_ENTRY(SegmentTableStats) LUXIR_ENTRY(MemoryStats) LUXIR_ENTRY(ScrubStats) LUXIR_ENTRY(InflightRequestStats) LUXIR_ENTRY(UncleanExitStats)
LUXIR_ENTRY(HistogramStats) LUXIR_ENTRY(ActivityStats) LUXIR_ENTRY(TransportStats) LUXIR_ENTRY(UpdateAdmissionStats) LUXIR_ENTRY(ServiceStats) LUXIR_ENTRY(HostStats) LUXIR_ENTRY(SystemStats) LUXIR_ENTRY(ProcessIoStats) LUXIR_ENTRY(ProcessStats) LUXIR_ENTRY(CpuTimes) LUXIR_ENTRY(HostCpuStats) LUXIR_ENTRY(HostMemoryStats) LUXIR_ENTRY(NetworkInterfaceStats) LUXIR_ENTRY(TcpStats) LUXIR_ENTRY(DiskStats) LUXIR_ENTRY(FilesystemStats) LUXIR_ENTRY(PressureStats) LUXIR_ENTRY(CgroupStats) LUXIR_ENTRY(CgroupMemoryStats) LUXIR_ENTRY(CgroupCpuStats) LUXIR_ENTRY(CgroupTaskStats)
LUXIR_ENTRY(CacheControlRequest) LUXIR_ENTRY(CacheControlResponse) LUXIR_ENTRY(CacheEntryDump) LUXIR_ENTRY(CacheValueDump)
LUXIR_ENTRY(ShardCacheControl) LUXIR_ENTRY(CollectionCacheControl)
LUXIR_ENTRY(AllReplicas) LUXIR_ENTRY(ReplicaRequirement) LUXIR_ENTRY(ReplicationCatalog) LUXIR_ENTRY(ReplicationCatalogEntry) LUXIR_ENTRY(ReplicationTenant) LUXIR_ENTRY(ReplicationInstalled)
#undef LUXIR_ENTRY

} // namespace luxir::api
