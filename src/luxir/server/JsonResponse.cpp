// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "JsonResponse.h"
#include "NdjsonControl.h"
#include "luxir/reader/Postings.h"
#include "luxir/util/ApiError.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <variant>
#include <vector>

// glaze's SIMD/scalar string-escape scan kernels + its two-char escape table
// (used by the appendJsonString bulk path below).
#include <glaze/simd/simd.hpp>
#include <glaze/simd/avx.hpp>
#include <glaze/simd/neon.hpp>
#include <glaze/simd/sse.hpp>
#include <glaze/util/parse.hpp>

namespace luxir {

namespace {

// Scalar escape loop: the reference implementation, the short-string path,
// and the only path that renders exotic control characters (\u00xx).
// Force-inlined so the hot short-string case stays as cheap as it was when
// this WAS appendJsonString (the wrapper indirection measurably cost the
// id-sized-string benchmark otherwise).
[[gnu::always_inline]] inline void appendJsonStringScalar(std::string& out, std::string_view s) {
  out += '"';
  for (char c : s) {
    switch (c) {
      case '"':  out += R"(\")"; break;
      case '\\': out += R"(\\)"; break;
      case '\n': out += R"(\n)"; break;
      case '\r': out += R"(\r)"; break;
      case '\t': out += R"(\t)"; break;
      case '\b': out += R"(\b)"; break;
      case '\f': out += R"(\f)"; break;
      default:
        if ((unsigned char)c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), R"(\u%04x)", (unsigned)(unsigned char)c);
          out += buf;
        } else {
          // Pass UTF-8 bytes through unescaped; JSON permits raw UTF-8.
          out += c;
        }
    }
  }
  out += '"';
}

void appendJsonString(std::string& out, std::string_view s) {
  // Short strings stay scalar: below one SIMD block the kernels do nothing
  // and the resize bookkeeping costs more than it saves.
  if (s.size() < 32) {
    appendJsonStringScalar(out, s);
    return;
  }

  // Bulk path: glaze's escape-scan kernels (AVX2/SSE2/NEON blocks, flagging
  // '"', '\\', and <0x20 while memcpy-ing clean runs) with this renderer's
  // escaping as the write_escape callback.  glz::char_escape_table's
  // two-char set is exactly ours (\b \t \n \f \r \" \\).  Control chars
  // OUTSIDE that set need the six-byte \u00xx form, but this path reserves
  // only two output bytes per input byte - so they flag `exotic` and the
  // whole string restarts on the scalar path (they essentially never occur
  // in real text; correctness over speed there).
  const size_t base = out.size();
  bool exotic = false;
  out.resize_and_overwrite(base + 2 + 2 * s.size(), [&](char* p, size_t) -> size_t {
    const char* c = s.data();
    const char* const e = c + s.size();
    char* data = p + base;
    *data++ = '"';
    auto writeEscape = [&]() {
      const uint16_t escaped = glz::char_escape_table[(uint8_t)*c];
      if (escaped) {
        std::memcpy(data, &escaped, 2);
        data += 2;
      } else {
        exotic = true;  // \u00xx case; result is discarded and re-rendered
      }
      ++c;
    };
#if defined(GLZ_USE_AVX2)
    glz::detail::avx2_string_escape(c, e, data, s.size(), writeEscape);
#endif
#if defined(GLZ_USE_SSE2)
    glz::detail::sse2_string_escape(c, e, data, s.size(), writeEscape);
#elif defined(GLZ_USE_NEON)
    glz::detail::neon_string_escape(c, e, data, s.size(), writeEscape);
#endif
    for (; c < e; ++c) {  // tail: less than one SIMD block remains
      const uint16_t escaped = glz::char_escape_table[(uint8_t)*c];
      if (escaped) {
        std::memcpy(data, &escaped, 2);
        data += 2;
      } else if ((uint8_t)*c < 0x20) {
        exotic = true;
      } else {
        *data++ = *c;
      }
    }
    *data++ = '"';
    return (size_t)(data - p);
  });
  if (exotic) [[unlikely]] {
    out.resize(base);
    appendJsonStringScalar(out, s);
  }
}

// to_chars into a stack buffer, not std::format_to(back_inserter): identical
// bytes, but format's per-call machinery measured ~2x slower for whole-doc
// rendering (see BM_JsonRender).
template <bool Int64Str, typename Integer>
void appendInt(std::string& out, Integer v) {
  [[maybe_unused]] bool quote = false;
  if constexpr (Int64Str) {
    constexpr int64_t safe = (int64_t{1} << 53) - 1;
    if constexpr (std::is_signed_v<Integer>) quote = v < -safe || v > safe;
    else quote = v > (uint64_t)safe;
    if (quote) out += '"';
  }
  char buf[24];
  auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, p);
  if constexpr (Int64Str) {
    if (quote) out += '"';
  }
}

template <typename F>
void appendFloating(std::string& out, F v) {
  // JSON has no NaN/Inf literals; emit null for the non-finite cases.
  if (!std::isfinite(v)) { out += "null"; return; }
  char buf[40];
  auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  out.append(buf, p);
  // Keep floating tokens floating when parsed back, including signed zero.
  if (std::find(buf, p, '.') == p && std::find(buf, p, 'e') == p) out += ".0";
}

template <typename Repeated, typename Emit>
void appendArray(std::string& out, const Repeated& v, Emit&& emit) {
  out += '[';
  bool first = true;
  for (const auto& e : v) {
    if (!first) out += ',';
    first = false;
    emit(e);
  }
  out += ']';
}

template <bool Int64Str>
void appendOpVal(std::string& out, const luxir::api::Val& val);

// Per-cell renderers, one per column kind.  Missing renders as null: scalar
// columns by the exact missing_val sentinel, multi-valued columns by empty
// array (a present-but-empty list is indistinguishable from missing and also
// maps to null), vectors by the unset f32 oneof, values by an unset kind.  Out-of-range slots render
// null.  resolveCellFn dispatches a column's variant ONCE; the row walk then
// calls the resolved function per cell.
using CellFn = void (*)(std::string&, const luxir::api::Column&, size_t);

namespace cell {
void str(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColStr>(col.kind);
  if (i < c.v.size() && c.v[i] != c.missing_val) appendJsonString(out, c.v[i]);
  else out += "null";
}
template <bool Int64Str>
void int64(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColInt>(col.kind);
  if (i < c.v.size() && c.v[i] != c.missing_val) appendInt<Int64Str>(out, c.v[i]);
  else out += "null";
}
void flt(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColFloat>(col.kind);
  if (i < c.v.size() && c.v[i] != c.missing_val) appendFloating(out, c.v[i]);
  else out += "null";
}
void dbl(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColDouble>(col.kind);
  if (i < c.v.size() && c.v[i] != c.missing_val) appendFloating(out, c.v[i]);
  else out += "null";
}
void arrStr(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ArrArrStr>(col.kind);
  if (i < c.v.size() && !c.v[i].v.empty())
    appendArray(out, c.v[i].v, [&out](const auto& s){ appendJsonString(out, s); });
  else out += "null";
}
template <bool Int64Str>
void arrInt(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ArrArrInt>(col.kind);
  if (i < c.v.size() && !c.v[i].v.empty())
    appendArray(out, c.v[i].v, [&out](int64_t x){ appendInt<Int64Str>(out, x); });
  else out += "null";
}
void arrFlt(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ArrArrFloat>(col.kind);
  if (i < c.v.size() && !c.v[i].v.empty())
    appendArray(out, c.v[i].v, [&out](float x){ appendFloating(out, x); });
  else out += "null";
}
void arrDbl(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ArrArrDouble>(col.kind);
  if (i < c.v.size() && !c.v[i].v.empty())
    appendArray(out, c.v[i].v, [&out](double x){ appendFloating(out, x); });
  else out += "null";
}
void vec(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColVector>(col.kind);
  if (i < c.v.size() && c.v[i].f32.has_value())
    appendArray(out, c.v[i].f32->v, [&out](float x){ appendFloating(out, x); });
  else out += "null";
}
void multiVec(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::MultiVector>(col.kind);
  if (i < c.v.size() && !c.v[i].v.empty()) {
    appendArray(out, c.v[i].v, [&out](const luxir::api::Vector& v){
      if (v.f32.has_value()) appendArray(out, v.f32->v, [&out](float x){ appendFloating(out, x); });
      else out += "null";
    });
  } else out += "null";
}
template <bool Int64Str>
void val(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColVal>(col.kind);
  if (i < c.v.size() && !c.v[i].isNull()) appendOpVal<Int64Str>(out, c.v[i]);
  else out += "null";
}
void nul(std::string& out, const luxir::api::Column&, size_t) { out += "null"; }
// The source column holds each document's JSON text, which is spliced in as is.
void rawStr(std::string& out, const luxir::api::Column& col, size_t i) {
  auto& c = std::get<luxir::api::ColStr>(col.kind);
  if (i < c.v.size() && c.v[i] != c.missing_val) out.append(c.v[i]);
  else out += "null";
}
} // namespace cell

template <bool Int64Str>
CellFn resolveCellFn(const luxir::api::Column& col) {
  if (std::holds_alternative<luxir::api::ColStr>(col.kind)) return cell::str;
  if (std::holds_alternative<luxir::api::ColInt>(col.kind)) return cell::int64<Int64Str>;
  if (std::holds_alternative<luxir::api::ColFloat>(col.kind)) return cell::flt;
  if (std::holds_alternative<luxir::api::ColDouble>(col.kind)) return cell::dbl;
  if (std::holds_alternative<luxir::api::ArrArrStr>(col.kind)) return cell::arrStr;
  if (std::holds_alternative<luxir::api::ArrArrInt>(col.kind)) return cell::arrInt<Int64Str>;
  if (std::holds_alternative<luxir::api::ArrArrFloat>(col.kind)) return cell::arrFlt;
  if (std::holds_alternative<luxir::api::ArrArrDouble>(col.kind)) return cell::arrDbl;
  if (std::holds_alternative<luxir::api::ColVal>(col.kind)) return cell::val<Int64Str>;
  if (std::holds_alternative<luxir::api::ColVector>(col.kind)) return cell::vec;
  if (std::holds_alternative<luxir::api::MultiVector>(col.kind)) return cell::multiVec;
  return cell::nul;
}

// Facet bucket IDs are always present. Unlike document columns, their Column
// storage does not use missing_val sentinels.
template <bool Int64Str>
void appendBucketId(std::string& out, const luxir::api::Column& col, size_t i) {
  if (auto* c = std::get_if<luxir::api::ColInt>(&col.kind)) {
    if (i < c->v.size()) appendInt<Int64Str>(out, c->v[i]);
    else out += "null";
  } else if (auto* c = std::get_if<luxir::api::ColStr>(&col.kind)) {
    if (i < c->v.size()) appendJsonString(out, c->v[i]);
    else out += "null";
  } else if (auto* c = std::get_if<luxir::api::ColFloat>(&col.kind)) {
    if (i < c->v.size()) appendFloating(out, c->v[i]);
    else out += "null";
  } else if (auto* c = std::get_if<luxir::api::ColDouble>(&col.kind)) {
    if (i < c->v.size()) appendFloating(out, c->v[i]);
    else out += "null";
  } else {
    resolveCellFn<Int64Str>(col)(out, col, i);
  }
}

template <bool Int64Str>
void appendFacetSlot(std::string& out, const luxir::api::Val& val, size_t i);

// Document i is the merge of columns row i and docs[i] (see the DocList
// contract); pure-rows and pure-columns are the degenerate cases.  Column
// slots keep the sentinel rendering (missing -> null); row maps signal
// missing structurally (key absent), so they are emitted as-is.
//
// Each column is resolved ONCE into a plan entry (pre-escaped ","key":"
// prefix + per-kind cell function); the row walk then just executes the
// plan, instead of re-dispatching the column variant and re-escaping the
// field name for every cell.  Row maps (docs[i]) are heterogeneous by
// nature and stay per-value.
struct ColPlan {
  std::string key;  // ","name":" (first column omits the comma)
  CellFn fn;
  const luxir::api::Column* col;
};

template <bool Int64Str>
std::vector<ColPlan> buildColPlan(const luxir::api::DocList& docs) {
  std::vector<ColPlan> plan;
  plan.reserve(docs.columns.size());
  for (const auto& [name, col] : docs.columns) {
    auto& p = plan.emplace_back();
    if (plan.size() > 1) p.key += ',';
    appendJsonString(p.key, name);
    p.key += ':';
    p.fn = Postings::isSourceField(name) && std::holds_alternative<luxir::api::ColStr>(col.kind) ? cell::rawStr
                                                                                     : resolveCellFn<Int64Str>(col);
    p.col = &col;
  }
  return plan;
}

// One document object: the merge of the planned dense columns and doc i's
// sparse row map (a field name never appears in both).
template <bool Int64Str, bool Collapsed>
void appendDocObject(std::string& out, const std::vector<ColPlan>& plan,
                     const luxir::api::DocList& docs, size_t i) {
  out += '{';
  for (const auto& p : plan) {
    out += p.key;
    p.fn(out, *p.col, i);
  }
  bool first = plan.empty();
  if (i < docs.docs.size()) {
    for (const auto& [name, val] : docs.docs[i].fields) {
      if (!first) out += ',';
      first = false;
      appendJsonString(out, name);
      out += ':';
      if (Postings::isSourceField(name) && std::holds_alternative<std::string_view>(val->kind)) {
        out.append(std::get<std::string_view>(val->kind));
      } else {
        appendOpVal<Int64Str>(out, *val);
      }
    }
  }
  if constexpr (Collapsed) {
    assert(i < docs.groups->keys.size());
    if (!first) out += ',';
    const auto& group = docs.groups->keys[i];
    out += R"("_group_":{"val":)";
    if (group.singleton) {
      out += R"(null,"singleton":true)";
    } else {
      bool tuple = group.component.size() != 1;
      if (tuple) out += '[';
      for (size_t c = 0; c < group.component.size(); c++) {
        if (c) out += ',';
        const auto& value = group.component[c].value;
        if (const auto* str = std::get_if<std::string_view>(&value)) appendJsonString(out, *str);
        else if (const auto* number = std::get_if<int64_t>(&value)) appendInt<Int64Str>(out, *number);
        else if (const auto* boolean = std::get_if<bool>(&value)) out += *boolean ? "true" : "false";
        else if (const auto* number = std::get_if<double>(&value)) appendFloating(out, *number);
        else out += "null";
      }
      if (tuple) out += ']';
    }
    if (!docs.groups->counts.empty()) {
      out += R"(,"count":)";
      appendInt<Int64Str>(out, docs.groups->counts[i]);
    }
    if (!docs.groups->ranks.empty() && !docs.groups->ranks[i].v.empty()) {
      out += R"(,"rank":)";
      luxir::api::Val rank;
      rank.kind = docs.groups->ranks[i];
      appendOpVal<Int64Str>(out, rank);
    }
    for (const auto& [name, column] : docs.groups->ops) {
      out += ',';
      appendJsonString(out, name);
      out += ':';
      appendFacetSlot<Int64Str>(out, *column, i);
    }
    out += '}';
  }
  out += '}';
}

template <bool Int64Str>
void appendDocs(std::string& out, const luxir::api::DocList& docs) {
  size_t numDocs = (size_t)docs.row_count;
  out += '[';
  if (numDocs == 0) {
    out += ']';
    return;
  }
  auto plan = buildColPlan<Int64Str>(docs);
  auto appendRows = [&]<bool Collapsed>() {
    for (size_t i = 0; i < numDocs; i++) {
      if (i) out += ',';
      appendDocObject<Int64Str, Collapsed>(out, plan, docs, i);
    }
  };
  if (!docs.groups) appendRows.template operator()<false>();
  else appendRows.template operator()<true>();
  out += ']';
}

void appendWarnings(std::string& out, std::span<const luxir::api::Warning> warnings) {
  out += '[';
  for (size_t i = 0; i < warnings.size(); i++) {
    if (i) out += ',';
    out += R"({"code":)";
    appendJsonString(out, warnings[i].code);
    out += R"(,"message":)";
    appendJsonString(out, warnings[i].message);
    out += '}';
  }
  out += ']';
}

// The error object; `fields` (pairs of name and value) render as its
// "fields" object when there are any.
template <class Fields>
void appendError(std::string& out, std::string_view kind, std::string_view code,
                        std::string_view message, const Fields& fields) {
  out += R"({"kind":)";
  appendJsonString(out, kind);
  out += R"(,"code":)";
  appendJsonString(out, code);
  out += R"(,"message":)";
  appendJsonString(out, message);
  if (!fields.empty()) {
    out += R"(,"fields":{)";
    bool first = true;
    for (const auto& [name, value] : fields) {
      if (!first) out += ',';
      first = false;
      appendJsonString(out, name);
      out += ':';
      appendJsonString(out, value);
    }
    out += '}';
  }
  out += '}';
}

void appendError(std::string& out, const luxir::api::Error& error) {
  appendError(out, luxir::errorKindName((luxir::ErrorKind)error.kind), error.code, error.message, error.fields);
}

template <bool Int64Str>
void appendExecutionProfile(std::string& out, const luxir::api::ExecutionProfile& profile) {
  out += R"({"ops":[)";
  for (size_t opIndex = 0; opIndex < profile.ops.size(); opIndex++) {
    if (opIndex) out += ',';
    const auto& op = profile.ops[opIndex];
    out += R"({"name":)";
    appendJsonString(out, op.name);
    out += R"(,"pieces":[)";
    for (size_t pieceIndex = 0; pieceIndex < op.pieces.size(); pieceIndex++) {
      if (pieceIndex) out += ',';
      const auto& piece = op.pieces[pieceIndex];
      out += R"({"kind":)";
      appendJsonString(out, piece.kind);
      out += R"(,"segment":)";
      appendInt<Int64Str>(out, piece.segment);
      out += R"(,"max_doc":)";
      appendInt<Int64Str>(out, piece.max_doc);
      if (!piece.strategy.empty()) {
        out += R"(,"strategy":)";
        appendJsonString(out, piece.strategy);
      }
      if (piece.cardinality.has_value()) {
        out += R"(,"cardinality":)";
        appendInt<Int64Str>(out, *piece.cardinality);
      }
      if (piece.domain_size.has_value()) {
        out += R"(,"domain_size":)";
        appendInt<Int64Str>(out, *piece.domain_size);
      }
      out += R"(,"thread_id":)";
      appendInt<Int64Str>(out, piece.thread_id);
      out += R"(,"elapsed_us":)";
      appendInt<Int64Str>(out, piece.elapsed_us);
      if (!piece.details.empty()) {
        out += R"(,"details":[)";
        for (std::size_t d = 0; d < piece.details.size(); d++) {
          if (d) out += ',';
          appendJsonString(out, piece.details[d]);
        }
        out += ']';
      }
      out += '}';
    }
    out += "]}";
  }
  out += R"(],"heap_bytes":)";
  appendInt<Int64Str>(out, profile.heap_bytes);
  out += R"(,"heap_peak_bytes":)";
  appendInt<Int64Str>(out, profile.heap_peak_bytes);
  out += R"(,"pinned_bytes":)";
  appendInt<Int64Str>(out, profile.pinned_bytes);
  out += R"(,"pinned_peak_bytes":)";
  appendInt<Int64Str>(out, profile.pinned_peak_bytes);
  out += R"(,"read_rounds":)";
  appendInt<Int64Str>(out, profile.read_rounds);
  out += R"(,"read_ranges":)";
  appendInt<Int64Str>(out, profile.read_ranges);
  out += R"(,"read_bytes":)";
  appendInt<Int64Str>(out, profile.read_bytes);
  if (!profile.pin_protection.empty()) {
    out += R"(,"pin_protection":)";
    appendJsonString(out, profile.pin_protection);
  }
  out += '}';
}

template <bool Int64Str>
void appendOps(std::string& out,
               const luxir::api::map_view<std::string_view, ::hpp_proto::indirect_view<luxir::api::Val>>& ops) {
  out += '{';
  bool first = true;
  for (const auto& [name, val] : ops) {
    if (!first) out += ',';
    first = false;
    appendJsonString(out, name);
    out += ':';
    appendOpVal<Int64Str>(out, *val);
  }
  out += '}';
}

template <bool Int64Str>
void appendPinResults(std::string& out, std::span<const luxir::api::PinResult> pins) {
  appendArray(out, pins, [&](const auto& pin) {
    out += R"({"id":)";
    appendJsonString(out, pin.id);
    if (pin.at) {
      out += R"(,"at":)";
      appendInt<Int64Str>(out, *pin.at);
    } else if (pin.reserved) {
      out += R"(,"reserved":)";
      appendInt<Int64Str>(out, *pin.reserved);
    }
    using Reason = luxir::api::PinResult::DropReason;
    switch (pin.dropped) {
      case Reason::NONE: break;
      case Reason::UNAVAILABLE: out += R"(,"dropped":"unavailable")"; break;
      case Reason::FILTER: out += R"(,"dropped":"filter")"; break;
      case Reason::SELECTION: out += R"(,"dropped":"selection")"; break;
      case Reason::GROUP: out += R"(,"dropped":"group")"; break;
    }
    out += '}';
  });
}

void appendTypedSpan(std::string& out, const auto& value) {
  out += R"("start":)";
  appendInt<false>(out, value.start);
  out += R"(,"end":)";
  appendInt<false>(out, value.end);
  out += R"(,"name":)";
  appendJsonString(out, value.name);
}

void appendTypedValues(std::string& out, std::span<const luxir::api::TypedValue> values) {
  appendArray(out, values, [&](const auto& value) {
    out += '{';
    appendTypedSpan(out, value);
    out += R"(,"reading":)";
    constexpr std::string_view names[] = {"as_typed", "beginning", "other_case", "nearest",
                                           "open_end", "left_out", "limited", "not_found"};
    appendJsonString(out, names[(size_t)value.reading]);
    if (!value.values.empty()) {
      out += R"(,"values":)";
      appendArray(out, value.values, [&](auto text) { appendJsonString(out, text); });
    }
    out += '}';
  });
}

// Members shared by a named DocList and an unwrapped shorthand response.
template <bool Int64Str>
void appendDocListMembers(std::string& out, const luxir::api::DocList& docs) {
  // "found" is opt-in: omit it when absent so "not requested" is distinct
  // from "zero found".
  if (docs.found.has_value()) {
    out += R"("found":)";
    appendInt<Int64Str>(out, *docs.found);
    out += ',';
    if (docs.found_gte) out += R"("found_gte":true,)";
    if (docs.found_estimated) out += R"("found_estimated":true,)";
  }
  if (docs.found_complete.has_value()) {
    out += R"("found_complete":)";
    appendInt<Int64Str>(out, *docs.found_complete);
    out += ',';
  }
  if (docs.found_docs.has_value()) {
    out += R"("found_docs":)";
    appendInt<Int64Str>(out, *docs.found_docs);
    out += ',';
  }
  if (docs.found_groups.has_value()) {
    out += R"("found_groups":)";
    appendInt<Int64Str>(out, *docs.found_groups);
    out += ',';
  }
  if (docs.found_pinned.has_value()) {
    out += R"("found_pinned":)";
    appendInt<Int64Str>(out, *docs.found_pinned);
    out += ',';
  }
  if (!docs.pins.empty()) {
    out += R"("pins":)";
    appendPinResults<Int64Str>(out, docs.pins);
    out += ',';
  }
  if (!docs.typed_values.empty()) {
    out += R"("typed_values":)";
    appendTypedValues(out, docs.typed_values);
    out += ',';
  }
  out += R"("docs":)";
  appendDocs<Int64Str>(out, docs);
  if (!docs.ops.empty()) {
    out += R"(,"ops":)";
    appendOps<Int64Str>(out, docs.ops);
  }
}

template <bool Int64Str>
void appendDocList(std::string& out, const luxir::api::DocList& docs) {
  out += '{';
  appendDocListMembers<Int64Str>(out, docs);
  out += '}';
}

template <bool Int64Str>
void appendFacetSlot(std::string& out, const luxir::api::Val& val, size_t i) {
  if (auto* arr = std::get_if<luxir::api::ArrDouble>(&val.kind)) {
    if (i < arr->v.size()) appendFloating(out, arr->v[i]);
    else out += "null";
  } else if (auto* arr = std::get_if<luxir::api::ArrFloat>(&val.kind)) {
    if (i < arr->v.size()) appendFloating(out, arr->v[i]);
    else out += "null";
  } else if (auto* arr = std::get_if<luxir::api::ArrInt>(&val.kind)) {
    if (i < arr->v.size()) appendInt<Int64Str>(out, arr->v[i]);
    else out += "null";
  } else if (auto* arr = std::get_if<luxir::api::ArrStr>(&val.kind)) {
    if (i < arr->v.size()) appendJsonString(out, arr->v[i]);
    else out += "null";
  } else if (auto* arr = std::get_if<luxir::api::ArrVal>(&val.kind)) {
    if (i < arr->v.size()) appendOpVal<Int64Str>(out, arr->v[i]);
    else out += "null";
  } else {
    out += "null";
  }
}

template <bool Int64Str>
void appendFacetResult(std::string& out, const luxir::api::FacetResult& facet) {
  out += R"({"buckets":[)";
  for (size_t i = 0; i < facet.counts.size(); i++) {
    if (i) out += ',';
    out += R"({"val":)";
    if (facet.bucket_ids.has_value()) appendBucketId<Int64Str>(out, *facet.bucket_ids, i);
    else out += "null";
    out += R"(,"count":)";
    appendInt<Int64Str>(out, facet.counts[i]);
    if (i < facet.text.size()) {
      out += R"(,"text":)";
      appendJsonString(out, facet.text[i]);
    }
    for (const auto& [name, val] : facet.ops) {
      out += ',';
      appendJsonString(out, name);
      out += ':';
      appendFacetSlot<Int64Str>(out, *val, i);
    }
    out += '}';
  }
  out += ']';
  if (facet.typed) {
    out += R"(,"typed":{)";
    appendTypedSpan(out, *facet.typed);
    out += '}';
  }
  if (facet.missing.has_value()) {
    out += R"(,"missing":)";
    appendInt<Int64Str>(out, *facet.missing);
  }
  if (facet.sum_other_counts.has_value()) {
    out += R"(,"sum_other_counts":)";
    appendInt<Int64Str>(out, *facet.sum_other_counts);
  }
  if (facet.next_after.has_value()) {
    out += R"(,"next_after":)";
    appendOpVal<Int64Str>(out, *facet.next_after);
  }
  out += '}';
}

template <bool Int64Str>
void appendOpVal(std::string& out, const luxir::api::Val& val) {
  if (std::holds_alternative<std::monostate>(val.kind) ||
      std::holds_alternative<google::protobuf::NullValue>(val.kind)) {
    out += "null";
  } else if (auto* s = std::get_if<std::string_view>(&val.kind)) {
    appendJsonString(out, *s);
  } else if (auto* i = std::get_if<int64_t>(&val.kind)) {
    appendInt<Int64Str>(out, *i);
  } else if (auto* d = std::get_if<double>(&val.kind)) {
    appendFloating(out, *d);
  } else if (auto* f = std::get_if<float>(&val.kind)) {
    appendFloating(out, *f);
  } else if (auto* b = std::get_if<bool>(&val.kind)) {
    out += *b ? "true" : "false";
  } else if (auto* docs = std::get_if<luxir::api::DocList>(&val.kind)) {
    appendDocList<Int64Str>(out, *docs);
  } else if (auto* facet = std::get_if<luxir::api::FacetResult>(&val.kind)) {
    appendFacetResult<Int64Str>(out, *facet);
  } else {
    if constexpr (Int64Str) {
      if (auto* integers = std::get_if<luxir::api::ArrInt>(&val.kind)) {
        appendArray(out, integers->v, [&](int64_t value) { appendInt<Int64Str>(out, value); });
        return;
      }
      if (auto* values = std::get_if<luxir::api::ArrVal>(&val.kind)) {
        appendArray(out, values->v, [&](const auto& value) { appendOpVal<Int64Str>(out, value); });
        return;
      }
      if (auto* map = std::get_if<luxir::api::Map>(&val.kind)) {
        appendOps<Int64Str>(out, map->fields);
        return;
      }
    }
    // The generated Val writer starts at offset zero, so serialize into a
    // temporary before appending the canonical form of the remaining arms.
    std::string tmp;
    if (luxir::api::write_json(val, tmp)) out += tmp;
    else out += "null";
  }
}

template <bool Int64Str>
std::string renderSearchResponseBody(const luxir::api::SearchResponse& resp, bool shorthand) {
  std::string out;
  out += '{';
  bool first = true;
  auto appendKey = [&](std::string_view name) {
    if (!first) out += ',';
    first = false;
    appendJsonString(out, name);
    out += ':';
  };
  if (!resp.request_id.empty()) {
    appendKey("request_id");
    appendJsonString(out, resp.request_id);
  }
  if (!resp.commit.empty()) {
    appendKey("commit");
    appendJsonString(out, resp.commit);
  }
  if (resp.took_us != 0) {  // final response only
    appendKey("took_us");
    appendInt<Int64Str>(out, resp.took_us);
  }
  if (resp.error.has_value()) {
    // A failed request carries no op results; warnings declared before the
    // failure still ride along.
    appendKey("error");
    appendError(out, *resp.error);
    if (!resp.warnings.empty()) {
      appendKey("warnings");
      appendWarnings(out, resp.warnings);
    }
    out += '}';
    return out;
  }

  const luxir::api::DocList* docs = nullptr;
  if (shorthand && resp.ops.size() == 1 && resp.ops.begin()->first == "q") {
    docs = std::get_if<luxir::api::DocList>(&resp.ops.begin()->second->kind);
  }
  // Unwrapping shorthand replaces the root with q's result. Explicit ops
  // retain their hierarchy; child ops are never merged with sibling ops.
  if (docs) {
    if (!first) out += ',';
    first = false;
    appendDocListMembers<Int64Str>(out, *docs);
  } else if (!resp.ops.empty()) {
    appendKey("ops");
    appendOps<Int64Str>(out, resp.ops);
  }
  if (!resp.warnings.empty()) {
    // declared degradations (the request was served, but not exactly as written)
    appendKey("warnings");
    appendWarnings(out, resp.warnings);
  }
  if (resp.profile.has_value()) {
    appendKey("profile");
    appendExecutionProfile<Int64Str>(out, *resp.profile);
  }
  if (resp.more) {
    appendKey("more");
    out += "true";
  }
  out += '}';
  return out;
}

static bool readsAsControlRecord(std::string_view json) {
  if (!mayBeStreamControl(json)) return false;
  std::pmr::monotonic_buffer_resource scratch;
  api::Map map;
  if (!api::read_json(map, json, scratch)) throw std::logic_error("malformed stored source for export");
  return classifyStreamControl(map) != NdjsonControl::DOCUMENT;
}

// Appends one exported source as a line NDJSON ingest reads back as that
// document: as it is, or wrapped in an inline _update_ when it would otherwise
// pass for a control record.
static void appendSourceLine(std::string& out, std::string_view json) {
  if (readsAsControlRecord(json)) {
    out += R"({"_update_":{"docs":[)";
    out.append(json);
    out += "]}}\n";
    return;
  }
  out.append(json);
  out += '\n';
}

template <bool Int64Str>
std::vector<DocRun> renderDocRuns(const luxir::api::SearchResponse& resp, bool sourceOnly) {
  std::vector<DocRun> runs;
  for (const auto& [name, val] : resp.ops) {
    if (const auto* dl = std::get_if<luxir::api::DocList>(&val->kind)) {
      auto& run = runs.emplace_back(DocRun{name, dl, {}});
      if (dl->row_count > 0 && sourceOnly) {
        // Placed in a dense column, or in the row maps (the docs format's default).
        const luxir::api::ColStr* strings = nullptr;
        for (const auto& [key, col] : dl->columns) {
          if (Postings::isSourceField(key)) strings = std::get_if<luxir::api::ColStr>(&col.kind);
        }
        for (size_t i = 0; i < (size_t)dl->row_count; i++) {
          // The engine fails a source=true request whose hit has no stored
          // source (SearchRequest::requireSource), so every row has one here.
          if (strings && i < strings->v.size() && strings->v[i] != strings->missing_val) {
            appendSourceLine(run.body, strings->v[i]);
            continue;
          }
          const std::string_view* text = nullptr;
          if (i < dl->docs.size()) {
            for (const auto& [key, val] : dl->docs[i].fields) {
              if (Postings::isSourceField(key)) text = std::get_if<std::string_view>(&val->kind);
            }
          }
          if (!text) throw std::logic_error("source export row missing stored source");
          appendSourceLine(run.body, *text);
        }
      } else if (dl->row_count > 0) {
        auto plan = buildColPlan<Int64Str>(*dl);
        auto appendRows = [&]<bool Collapsed>() {
          for (size_t i = 0; i < (size_t)dl->row_count; i++) {
            appendDocObject<Int64Str, Collapsed>(run.body, plan, *dl, i);
            run.body += '\n';
          }
        };
        if (!dl->groups) appendRows.template operator()<false>();
        else appendRows.template operator()<true>();
      }
    }
  }
  return runs;
}

template <bool Int64Str>
bool frameDocRun(const DocRun& run, DocLinesState& state,
                 std::span<const luxir::api::Warning> warnings, std::string& marker) {
  const luxir::api::DocList& docs = *run.docs;
  bool firstForOp =
      std::find(state.headeredOps.begin(), state.headeredOps.end(), run.op) ==
      state.headeredOps.end();
  // Found and the op's warnings go out with its first run, the request id with
  // the stream's first header. Degraded execution must not be silent,
  // and neither may correlation, so either forces a header even without
  // nonzero count_limit.
  bool haveFound = firstForOp && docs.found.has_value();
  bool haveFoundDocs = firstForOp && docs.found_docs.has_value();
  bool haveFoundGroups = firstForOp && docs.found_groups.has_value();
  bool haveFoundPinned = firstForOp && docs.found_pinned.has_value();
  bool havePins = firstForOp && !docs.pins.empty();
  bool haveTypedValues = firstForOp && !docs.typed_values.empty();
  bool haveWarnings = firstForOp && !warnings.empty();
  bool haveRequestId = !state.anyHeaderEmitted && !state.requestId.empty();
  // Multi-op framing: any change of op needs a marker for attribution.
  bool needMarker = state.multiOp && (firstForOp || run.op != state.currentOp);
  bool haveContent = haveFound || haveFoundDocs || haveFoundGroups || haveFoundPinned || havePins || haveTypedValues
      || haveWarnings || haveRequestId;
  if (run.body.empty() && !haveContent) return false;  // nothing to say

  if (haveContent || needMarker) {
    marker += R"({"_header_":{)";
    bool first = true;
    if (haveRequestId) {
      marker += R"("request_id":)";
      appendJsonString(marker, state.requestId);
      first = false;
    }
    if (state.multiOp) {
      if (!first) marker += ',';
      marker += R"("op":)";
      appendJsonString(marker, run.op);
      first = false;
    }
    if (haveFound) {
      if (!first) marker += ',';
      marker += R"("found":)";
      appendInt<Int64Str>(marker, *docs.found);
      if (docs.found_gte) marker += R"(,"found_gte":true)";
      if (docs.found_estimated) marker += R"(,"found_estimated":true)";
      if (docs.found_complete) {
        marker += R"(,"found_complete":)";
        appendInt<Int64Str>(marker, *docs.found_complete);
      }
      first = false;
    }
    if (haveFoundDocs) {
      if (!first) marker += ',';
      marker += R"("found_docs":)";
      appendInt<Int64Str>(marker, *docs.found_docs);
      first = false;
    }
    if (haveFoundGroups) {
      if (!first) marker += ',';
      marker += R"("found_groups":)";
      appendInt<Int64Str>(marker, *docs.found_groups);
      first = false;
    }
    if (haveFoundPinned) {
      if (!first) marker += ',';
      marker += R"("found_pinned":)";
      appendInt<Int64Str>(marker, *docs.found_pinned);
      first = false;
    }
    if (havePins) {
      if (!first) marker += ',';
      marker += R"("pins":)";
      appendPinResults<Int64Str>(marker, docs.pins);
      first = false;
    }
    if (haveTypedValues) {
      if (!first) marker += ',';
      marker += R"("typed_values":)";
      appendTypedValues(marker, docs.typed_values);
      first = false;
    }
    if (haveWarnings) {
      if (!first) marker += ',';
      marker += R"("warnings":)";
      appendWarnings(marker, warnings);
    }
    marker += "}}\n";
    state.anyHeaderEmitted = true;
  }
  if (firstForOp) state.headeredOps.push_back(run.op);
  state.currentOp = run.op;
  return true;
}

} // namespace

std::string renderSearchResponseBody(const luxir::api::SearchResponse& resp, bool shorthand,
                                    JsonResponseOptions options) {
  return options.int64Str ? renderSearchResponseBody<true>(resp, shorthand)
                          : renderSearchResponseBody<false>(resp, shorthand);
}

std::vector<DocRun> renderDocRuns(const luxir::api::SearchResponse& resp, bool sourceOnly,
                                  JsonResponseOptions options) {
  return options.int64Str ? renderDocRuns<true>(resp, sourceOnly) : renderDocRuns<false>(resp, sourceOnly);
}

bool frameDocRun(const DocRun& run, DocLinesState& state,
                 std::span<const luxir::api::Warning> warnings, std::string& marker,
                 JsonResponseOptions options) {
  return options.int64Str ? frameDocRun<true>(run, state, warnings, marker)
                          : frameDocRun<false>(run, state, warnings, marker);
}

std::string renderErrorBody(const ErrorInfo& info, std::string_view requestId) {
  std::string out = "{";
  if (!requestId.empty()) {
    out += R"("request_id":)";
    appendJsonString(out, requestId);
    out += ',';
  }
  out += R"("error":)";
  appendError(out, errorKindName(info.kind), info.code, info.message, info.fields);
  out += '}';
  return out;
}

} // namespace luxir
