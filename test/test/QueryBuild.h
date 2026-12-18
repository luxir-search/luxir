// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Arena-backed builders for the concrete luxir::api query/op constructs the OpCursor fluent
// helpers don't cover (boolean trees, knn, fusion sources, sorts). Every builder allocates
// nested spans into a caller-provided std::pmr::memory_resource (use OpCursor::mr() / the
// LocalReq's `mr`), which must outlive the request. All luxir::api types are trivially
// copyable with their nested data in the arena, so Query/SortSpec values can be passed and
// copied by value freely.
//
// Typical use:
//   auto& cur = req->topDocs("q");
//   cur.rawQuery() = qb::boolean(cur.mr(), {qb::match(cur.mr(), "body_w", "apple")}, {}, {},
//                                {qb::prefix(cur.mr(), "color_s", "re")});
//   qb::sort(cur, "name_s", qb::ASC);

#include <initializer_list>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "LocalReq.h"
#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"

namespace luxir::test::qb {

namespace api = luxir::api;
namespace build = luxir::api::build;

using SortDir = api::SortSpec_::SortDir;
inline constexpr SortDir UNKNOWN = SortDir::UNKNOWN;
inline constexpr SortDir ASC = SortDir::ASC;
inline constexpr SortDir DESC = SortDir::DESC;
using MatchOp = api::Match_::Operator;

// ---- leaf / wrapper Query builders (return a Query by value; nested data in `mr`) ----

inline api::Query all() {
  api::Query q;
  q.kind = true;  // the `all` arm
  return q;
}

inline api::Query match(std::pmr::memory_resource& mr, std::string_view field,
                        std::string_view value, MatchOp op = MatchOp::OPERATOR_UNSPECIFIED) {
  api::Query q;
  auto& m = q.kind.emplace<api::Match>();
  m.field = build::arenaStr(mr, field);
  auto* v = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  v->kind = build::arenaStr(mr, value);
  m.val = v;
  m.operator_ = op;
  return q;
}

// any_of over string values, copied into `mr`.
inline api::Query anyOf(std::pmr::memory_resource& mr, std::string_view field,
                        std::span<const std::string> values) {
  api::Query q;
  auto& a = q.kind.emplace<api::AnyOfQuery>();
  a.field = build::arenaStr(mr, field);
  auto* v = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  auto* strings = build::allocArray(v->kind.emplace<api::ArrStr>().v, values.size(), mr);
  for (size_t i = 0; i < values.size(); ++i) strings[i] = build::arenaStr(mr, values[i]);
  a.values = v;
  return q;
}

inline api::Query prefix(std::pmr::memory_resource& mr, std::string_view field,
                         std::string_view prefix) {
  api::Query q;
  auto& p = q.kind.emplace<api::PrefixQuery>();
  p.field = build::arenaStr(mr, field);
  p.prefix = build::arenaStr(mr, prefix);
  return q;
}

inline api::Query wildcard(std::pmr::memory_resource& mr, std::string_view field,
                           std::string_view pattern) {
  api::Query q;
  auto& w = q.kind.emplace<api::WildcardQuery>();
  w.field = build::arenaStr(mr, field);
  w.pattern = build::arenaStr(mr, pattern);
  return q;
}

inline api::Query regex(std::pmr::memory_resource& mr, std::string_view field,
                        std::string_view pattern) {
  api::Query q;
  auto& r = q.kind.emplace<api::RegexQuery>();
  r.field = build::arenaStr(mr, field);
  r.pattern = build::arenaStr(mr, pattern);
  return q;
}

inline api::Query multiMatch(std::pmr::memory_resource& mr, std::string_view text,
                             std::initializer_list<api::WeightedField> fields,
                             api::MultiMatchQuery_::Mode mode = api::MultiMatchQuery_::Mode::COMBINED,
                             MatchOp op = MatchOp::OPERATOR_UNSPECIFIED) {
  api::Query q;
  auto& arm = q.kind.emplace<api::MultiMatchQuery>();
  arm.text = build::arenaStr(mr, text);
  auto* arr = build::allocArray(arm.fields, fields.size(), mr);
  size_t i = 0;
  for (auto field : fields) {
    field.field = build::arenaStr(mr, field.field);
    arr[i++] = field;
  }
  arm.mode = mode;
  arm.operator_ = op;
  return q;
}

inline api::Query exists(std::pmr::memory_resource& mr, std::string_view field) {
  api::Query q;
  auto& e = q.kind.emplace<api::ExistsQuery>();
  e.field = build::arenaStr(mr, field);
  return q;
}

// ---- range bound Vals: allocate a Val with one scalar arm in the arena ----
inline api::Val* valI64(std::pmr::memory_resource& mr, int64_t x) {
  auto* v = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  v->kind = x;
  return v;
}
inline api::Val* valF64(std::pmr::memory_resource& mr, double x) {
  auto* v = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  v->kind = x;
  return v;
}
inline api::Val* valStr(std::pmr::memory_resource& mr, std::string_view s) {
  auto* v = (api::Val*)mr.allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  v->kind = build::arenaStr(mr, s);
  return v;
}

// RangeQuery with explicit bound Vals (any may be nullptr for an open side).
// Build bounds with valI64 / valF64 / valStr.  Set at most one of gte/gt and
// one of lte/lt (the builder errors otherwise).
inline api::Query range(std::pmr::memory_resource& mr, std::string_view field,
                        api::Val* gte, api::Val* gt, api::Val* lte, api::Val* lt) {
  api::Query q;
  auto& r = q.kind.emplace<api::RangeQuery>();
  r.field = build::arenaStr(mr, field);
  if (gte) r.gte = gte;
  if (gt)  r.gt  = gt;
  if (lte) r.lte = lte;
  if (lt)  r.lt  = lt;
  return q;
}

inline api::Query geoBox(std::pmr::memory_resource& mr, std::string_view field,
                         double minLat, double maxLat, double minLon,
                         double maxLon) {
  api::Query q;
  auto& g = q.kind.emplace<api::GeoBoxQuery>();
  g.field = build::arenaStr(mr, field);
  g.min_lat = minLat;
  g.max_lat = maxLat;
  g.min_lon = minLon;
  g.max_lon = maxLon;
  return q;
}

inline api::Query geoDistance(std::pmr::memory_resource& mr,
                              std::string_view field, double lat, double lon,
                              double radiusMeters) {
  api::Query q;
  auto& g = q.kind.emplace<api::GeoDistanceQuery>();
  g.field = build::arenaStr(mr, field);
  g.lat = lat;
  g.lon = lon;
  g.radius_meters = radiusMeters;
  return q;
}

// Rings are (lat, lon) vertex lists.
using GeoRing = std::vector<std::pair<double, double>>;

struct GeoPolygonRings {
  GeoRing outer;
  std::vector<GeoRing> holes = {};
};

inline api::Query geoPolygon(std::pmr::memory_resource& mr, std::string_view field,
                             const std::vector<GeoPolygonRings>& polygons) {
  auto ring = [&mr](const GeoRing& points) {
    std::span<const api::GeoLatLon> out;
    auto* data = build::allocArray(out, points.size(), mr);
    for (size_t i = 0; i < points.size(); i++) {
      data[i] = {points[i].first, points[i].second};
    }
    return out;
  };
  api::Query q;
  auto& g = q.kind.emplace<api::GeoPolygonQuery>();
  g.field = build::arenaStr(mr, field);
  auto* out = build::allocArray(g.polygons, polygons.size(), mr);
  for (size_t p = 0; p < polygons.size(); p++) {
    out[p].points = ring(polygons[p].outer);
    auto* holes = build::allocArray(out[p].holes, polygons[p].holes.size(), mr);
    for (size_t h = 0; h < polygons[p].holes.size(); h++) holes[h].points = ring(polygons[p].holes[h]);
  }
  return q;
}

inline api::Query fuzzy(std::pmr::memory_resource& mr, std::string_view field,
                        std::string_view term, int maxEdits = -1, int prefixLength = -1,
                        int maxExpansions = 0) {
  api::Query q;
  auto& f = q.kind.emplace<api::FuzzyQuery>();
  f.field = build::arenaStr(mr, field);
  f.term = build::arenaStr(mr, term);
  if (maxEdits >= 0) f.max_edits = maxEdits;
  if (prefixLength >= 0) f.prefix_length = prefixLength;
  if (maxExpansions > 0) f.max_expansions = maxExpansions;
  return q;
}

inline api::Query phraseWords(std::pmr::memory_resource& mr, std::string_view field,
                              std::initializer_list<std::string_view> words) {
  api::Query q;
  auto& p = q.kind.emplace<api::PhraseQuery>();
  p.field = build::arenaStr(mr, field);
  std::string_view* a = build::allocArray(p.words, words.size(), mr);
  std::size_t i = 0;
  for (auto w : words) a[i++] = build::arenaStr(mr, w);
  return q;
}

inline api::Query matchPhrasePrefix(std::pmr::memory_resource& mr, std::string_view field,
                                    std::string_view text, int32_t slop = 0,
                                    int32_t maxExpansions = 0) {
  api::Query q;
  auto& p = q.kind.emplace<api::MatchPhrasePrefixQuery>();
  p.field = build::arenaStr(mr, field);
  p.text = build::arenaStr(mr, text);
  p.slop = slop;
  p.max_expansions = maxExpansions;
  return q;
}

inline api::Query phraseText(std::pmr::memory_resource& mr, std::string_view field,
                             std::string_view text) {
  api::Query q;
  auto& p = q.kind.emplace<api::PhraseQuery>();
  p.field = build::arenaStr(mr, field);
  p.text = build::arenaStr(mr, text);
  return q;
}

inline api::Query knn(std::pmr::memory_resource& mr, std::string_view field,
                      std::span<const float> vec, int k, int nprobe = 0, bool exact = false,
                      int refineCandidates = 0, float minScanFraction = 0,
                      std::optional<float> similarity = std::nullopt) {
  api::Query q;
  auto& kq = q.kind.emplace<api::KnnQuery>();
  kq.similarity = similarity;
  kq.field = build::arenaStr(mr, field);
  auto& v = kq.query.emplace();
  auto& f32 = v.f32.emplace();
  float* a = build::allocArray(f32.v, vec.size(), mr);
  std::copy(vec.begin(), vec.end(), a);
  kq.k = k;
  kq.exact = exact;
  kq.refine_candidates = refineCandidates;
  if (nprobe != 0 || minScanFraction != 0) {
    auto& ivf = kq.ivf.emplace();
    ivf.nprobe = nprobe;
    ivf.min_scan_fraction = minScanFraction;
  }
  return q;
}
inline api::Query knn(std::pmr::memory_resource& mr, std::string_view field,
                      std::initializer_list<float> vec, int k, int nprobe = 0,
                      bool exact = false, int refineCandidates = 0, float minScanFraction = 0,
                      std::optional<float> similarity = std::nullopt) {
  return knn(mr, field, std::span<const float>(vec.begin(), vec.size()), k, nprobe, exact,
             refineCandidates, minScanFraction, similarity);
}

inline api::Query constantScore(std::pmr::memory_resource& mr, const api::Query& inner,
                                std::optional<float> score = std::nullopt) {
  api::Query q;
  auto& c = q.kind.emplace<api::ConstantScoreQuery>();
  auto* p = (api::Query*)mr.allocate(sizeof(api::Query), alignof(api::Query));
  new (p) api::Query(inner);
  c.query = p;
  c.score = score;
  return q;
}

inline api::Query toParent(std::pmr::memory_resource& mr, std::string_view path,
                           const api::Query& inner, std::string_view score = "max") {
  api::Query query;
  auto& join = query.kind.emplace<api::ToParentQuery>();
  join.path = build::arenaStr(mr, path);
  join.score = build::arenaStr(mr, score);
  auto* child = (api::Query*)mr.allocate(sizeof(api::Query), alignof(api::Query));
  new (child) api::Query(inner);
  join.query = child;
  return query;
}

inline api::Query boost(std::pmr::memory_resource& mr, const api::Query& inner,
                        std::optional<float> factor = std::nullopt) {
  api::Query q;
  auto& b = q.kind.emplace<api::BoostQuery>();
  auto* p = (api::Query*)mr.allocate(sizeof(api::Query), alignof(api::Query));
  new (p) api::Query(inner);
  b.query = p;
  b.boost = factor;
  return q;
}

inline api::Query rescore(std::pmr::memory_resource& mr,
                          const api::Query& inner, std::string_view expr) {
  api::Query q;
  auto& r = q.kind.emplace<api::RescoreQuery>();
  auto* p = (api::Query*)mr.allocate(sizeof(api::Query), alignof(api::Query));
  new (p) api::Query(inner);
  r.query = p;
  r.expr = build::arenaStr(mr, expr);
  return q;
}

// ---- boolean: copy the clause lists into arena spans ----
inline void setSpan(std::span<const api::Query>& target, std::pmr::memory_resource& mr,
                    std::span<const api::Query> src) {
  if (src.empty()) { target = {}; return; }
  api::Query* a = build::allocArray(target, src.size(), mr);
  std::copy(src.begin(), src.end(), a);
}

inline api::Query boolean(std::pmr::memory_resource& mr, std::span<const api::Query> required,
                          std::span<const api::Query> optional = {},
                          std::span<const api::Query> prohibited = {},
                          std::span<const api::Query> filter = {}, int minMatch = 0) {
  api::Query q;
  auto& b = q.kind.emplace<api::BooleanQuery>();
  setSpan(b.required, mr, required);
  setSpan(b.optional, mr, optional);
  setSpan(b.prohibited, mr, prohibited);
  setSpan(b.filter, mr, filter);
  b.min_match = minMatch;
  return q;
}
inline api::Query boolean(std::pmr::memory_resource& mr,
                          std::initializer_list<api::Query> required,
                          std::initializer_list<api::Query> optional = {},
                          std::initializer_list<api::Query> prohibited = {},
                          std::initializer_list<api::Query> filter = {}, int minMatch = 0) {
  return boolean(mr, std::span<const api::Query>(required.begin(), required.size()),
                 std::span<const api::Query>(optional.begin(), optional.size()),
                 std::span<const api::Query>(prohibited.begin(), prohibited.size()),
                 std::span<const api::Query>(filter.begin(), filter.size()), minMatch);
}

// dis_max: the best-scoring query plus tie times the others.
inline api::Query disMax(std::pmr::memory_resource& mr, std::initializer_list<api::Query> queries,
                         std::optional<float> tie = std::nullopt) {
  api::Query q;
  auto& d = q.kind.emplace<api::DisMaxQuery>();
  setSpan(d.queries, mr, std::span<const api::Query>(queries.begin(), queries.size()));
  d.tie = tie;
  return q;
}

// ---- TopDocs / facet field setters via an OpCursor ----

// Set the cursor op's query to a pre-built Query.
inline OpCursor& setQuery(OpCursor& cur, const api::Query& q) {
  cur.rawQuery() = q;
  return cur;
}

// Append a sort spec to the cursor op (TopDocs / FieldFacet).
inline OpCursor& sort(OpCursor& cur, std::string_view expr,
                      SortDir dir = SortDir::UNKNOWN) {
  auto& mr = cur.mr();
  std::span<const api::SortSpec>* sorts = nullptr;
  std::visit([&](auto& op) {
    if constexpr (requires { op.sort; }) sorts = &op.sort;
  }, cur.rawOp().kind);
  assert(sorts && "sort() on an op without sorts");
  auto old = *sorts;
  api::SortSpec* a = build::allocArray(*sorts, old.size() + 1, mr);
  for (std::size_t i = 0; i < old.size(); i++) a[i] = old[i];
  a[old.size()].expr = build::arenaStr(mr, expr);
  a[old.size()].dir = dir;
  return cur;
}

// Append a sort with one scalar variable. More variables can be supplied by
// constructing SortSpec::vars directly with build::mapSlot and the final cap.
template <typename T>
inline OpCursor& sortVar(OpCursor& cur, std::string_view expr,
                         std::string_view name, T value,
                         SortDir dir = SortDir::UNKNOWN) {
  static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, double>);
  sort(cur, expr, dir);
  std::span<const api::SortSpec>* sorts = nullptr;
  std::visit([&](auto& op) {
    if constexpr (requires { op.sort; }) sorts = &op.sort;
  }, cur.rawOp().kind);
  assert(sorts != nullptr && !sorts->empty());
  auto& spec = const_cast<api::SortSpec&>(sorts->back());
  api::Val* variable = build::mapSlot<api::Val>(spec.vars, 1, name, cur.mr());
  variable->kind = value;
  return cur;
}

// SparseQuery from a string-keyed map: {term -> weight}.
inline api::Query sparse(std::pmr::memory_resource& mr, std::string_view field,
                         std::initializer_list<std::pair<std::string_view, float>> entries) {
  api::Query q;
  auto& sq = q.kind.emplace<api::SparseQuery>();
  sq.field = build::arenaStr(mr, field);
  using Pair = std::pair<std::string_view, float>;
  Pair* a = (Pair*)mr.allocate(sizeof(Pair) * entries.size(), alignof(Pair));
  std::size_t i = 0;
  for (const auto& [term, weight] : entries) {
    a[i++] = {build::arenaStr(mr, term), weight};
  }
  sq.query = api::map_view<std::string_view, float>(
      std::span<const Pair>(a, entries.size()));
  return q;
}

// SparseQuery from parallel uint32 indices + float values arrays.
inline api::Query sparseArrays(std::pmr::memory_resource& mr, std::string_view field,
                               std::span<const uint32_t> indices,
                               std::span<const float> values) {
  api::Query q;
  auto& sq = q.kind.emplace<api::SparseQuery>();
  sq.field = build::arenaStr(mr, field);
  uint32_t* ia = build::allocArray(sq.indices, indices.size(), mr);
  std::copy(indices.begin(), indices.end(), ia);
  float* va = build::allocArray(sq.values, values.size(), mr);
  std::copy(values.begin(), values.end(), va);
  return q;
}

}  // namespace luxir::test::qb
