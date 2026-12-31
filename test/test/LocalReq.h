// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "TestUtils.h"
#include "luxir/api/weighted_field.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/SearchEngine.h"

#include <cassert>
#include <deque>
#include <span>
#include <variant>

namespace luxir::test {

// SearchResponse.error is present exactly when the request failed.
inline bool hasError(const RespProto& r) { return r.error.has_value(); }
inline std::string errorMessage(const RespProto& r) {
  return r.error ? std::string(r.error->message) : std::string();
}
inline std::string errorCode(const RespProto& r) {
  return r.error ? std::string(r.error->code) : std::string();
}

// Base-from-member: holds the NON-OWNING request view so it exists before the SearchRequest
// base ctor (which borrows it) runs.
struct LocalReqViewHolder {
  ReqProto view;
};

using OpsMap = luxir::api::map_view<std::string_view, ::hpp_proto::indirect_view<luxir::api::SearchOp>>;

class LocalReq;

// Fluent cursor over one op (or the request root). Cursors are owned by LocalReq in a
// std::deque, so a reference stays valid as later chain calls add more cursors. The configure
// methods assert the op kind. Descend with topDocs()/facet(); aggregate helpers
// add an ExprOp leaf and return the calling cursor. Climb back with end().
//
// The concrete luxir::api classes are the public API: reads go through their named accessors
// (val.docList()/asDouble(), map_view.find). This cursor only hides the ARENA/build-by-backing
// mechanics on the write side. For rare wrapper queries (ConstantScore) use
// rawQuery() and build the wrapper chain on the concrete classes directly.
class OpCursor {
  friend class LocalReq;
  LocalReq* req_;
  OpCursor* parent_;            // null at the root cursor
  luxir::api::SearchOp* op_;    // the op this cursor configures; null at root
  OpsMap* subOps_;              // ops map this cursor's children go into; null if op has none
  OpCursor(LocalReq* req, OpCursor* parent, luxir::api::SearchOp* op, OpsMap* subOps)
    : req_(req), parent_(parent), op_(op), subOps_(subOps) {}

public:
  // --- descend: add a sub-op into this cursor's ops map, return its cursor ---
  OpCursor& topDocs(std::string_view name);
  OpCursor& facet(std::string_view name, std::string_view field);       // FieldFacet
  OpCursor& rangeFacet(std::string_view name, std::string_view field);  // RangeFacet
  OpCursor& avg(std::string_view name, std::string_view field);
  OpCursor& sum(std::string_view name, std::string_view field);
  OpCursor& min(std::string_view name, std::string_view field);
  OpCursor& max(std::string_view name, std::string_view field);
  OpCursor& expr(std::string_view name, std::string_view expression);   // ExprOp leaf
  template <typename T>
  OpCursor& expr(std::string_view name, std::string_view expression,
                 std::string_view varName, T value);                    // ExprOp + one var

  // --- configure a TopDocs/Fusion op (assert kind) ---
  OpCursor& allQuery();
  OpCursor& existsQuery(std::string_view field);
  OpCursor& matchQuery(std::string_view field, std::string_view value);
  OpCursor& matchQuery(std::string_view field, std::string_view value, luxir::api::Match_::Operator op);
  OpCursor& filter(const luxir::api::Query& query,
                   std::initializer_list<std::string_view> exceptOps = {});
  OpCursor& matchFilter(std::string_view field, std::string_view value);
  OpCursor& prefixQuery(std::string_view field, std::string_view prefix, int maxExpansions = 0);
  OpCursor& wildcardQuery(std::string_view field, std::string_view pattern);
  OpCursor& regexQuery(std::string_view field, std::string_view pattern);
  OpCursor& fuzzyQuery(std::string_view field, std::string_view term,
                       int maxEdits = -1, int prefixLength = -1, int maxExpansions = 0);
  // Without other `names`, any field can be typed as name:value.
  OpCursor& simpleQuery(std::string_view q, std::initializer_list<std::string> fieldNames,
                        std::initializer_list<std::string_view> names = {"*"});
  OpCursor& exprQuery(std::string_view q);
  OpCursor& phraseQuery(std::string_view field, std::initializer_list<std::string> words);
  OpCursor& phraseText(std::string_view field, std::string_view text);
  OpCursor& phraseTerms(std::string_view field, std::initializer_list<std::string> terms);
  OpCursor& fields(std::initializer_list<std::string> fieldNames);
  OpCursor& fields(std::span<const std::string> fieldNames);
  OpCursor& batchSize(int32_t n);
  OpCursor& countLimit(int64_t n = -1);
  OpCursor& getScores(bool v = true);
  OpCursor& minScore(float v);
  OpCursor& matchedQueries(bool scores = false);  // every name; TopDocs / Fusion, by op kind
  OpCursor& documentFormat(luxir::api::DocFormat v);
  OpCursor& withStats() { return countLimit().getScores(); }

  // --- configure a facet op ---
  OpCursor& limit(int64_t n);     // TopDocs / Fusion / FieldFacet, by op kind
  OpCursor& offset(int64_t n);    // TopDocs / Fusion, by op kind
  OpCursor& mincount(int64_t n);  // FieldFacet / RangeFacet
  OpCursor& range(int64_t start, int64_t end, int64_t gap);  // RangeFacet bounds
  OpCursor& rangeFp(double start, double end, double gap);
  OpCursor& range(std::string_view start, std::string_view end, int64_t gap);
  // RangeFacet bounds=DATA: fixed gap, optional origin and widening bounds.
  OpCursor& rangeData(int64_t gap, std::optional<int64_t> origin = std::nullopt,
                      std::optional<int64_t> start = std::nullopt,
                      std::optional<int64_t> end = std::nullopt);
  OpCursor& rangeDataFp(double gap);
  OpCursor& rangeDataCalendar(int32_t n, luxir::api::CalendarGap_::Unit unit,
                              std::string_view timeZone = {});
  OpCursor& calendarRange(
      std::string_view start, std::string_view end, int32_t n,
      luxir::api::CalendarGap_::Unit unit, std::string_view timeZone = {});

  // --- escape hatch: the mutable arena Query& of this TopDocs op, for wrapper queries
  //     (ConstantScore) the fluent helpers don't cover. ---
  luxir::api::Query& rawQuery();

  // --- escape hatches for op fields the fluent helpers don't cover (sort, knn, fusion
  //     sources, ...): the raw op this cursor configures, and the request build arena.
  //     Build directly on the concrete classes (see QueryBuild.h for arena helpers). ---
  luxir::api::SearchOp& rawOp() { return *op_; }
  std::pmr::memory_resource& mr();

  OpCursor& end() { return parent_ ? *parent_ : *this; }

private:
  luxir::api::TopDocs& asTopDocs();          // assert + return the TopDocs arm
  luxir::api::Query& getOrCreateQuery();      // get-or-create the TopDocs query
  OpCursor& aggregateExpr(std::string_view name, std::string_view fn,
                          std::string_view field);
};

// In-process search-request harness. Builds a CONCRETE luxir::api::SearchRequest (`view`)
// directly into the request arena via the OpCursor builder (no owning builder, no wire
// bridge). Responses are NON-OWNING views backed by per-response arenas, so reply() RETAINS
// each response (and its arena) until done() - it does not copy or free eagerly. Use the
// RAII handle (localReq()) so done() runs automatically.
class LocalReq : private LocalReqViewHolder, public SearchRequest {
  friend class OpCursor;

public:
  luxir::ArenaResource mr;                  // pmr view over the base arena for build helpers
  std::vector<SearchResponse*> responses;   // retained (arenas kept alive until done()), added under mutex

  static LocalReq* create(SearchEngine& engine, google::protobuf::Arena* arena = nullptr) {
    arena = arena ? arena : createArena();
    return luxir::arenaCreate<LocalReq>(*arena, engine, *arena);
  }

  LocalReq(SearchEngine& engine, google::protobuf::Arena& arena)
    : SearchRequest(engine, this->view, arena), mr(&arena), rootCursor_(this, nullptr, nullptr, &view.ops) {
  }

  ReplyStatus reply(SearchResponse& response) override {
    // took_us differs on every execution; tests compare whole responses.
    response.proto.took_us = 0;
    // Several streaming ops of one request can reply at the same time.
    std::lock_guard lock(mutex);
    responses.push_back(&response);  // retain; the response's arena stays alive until done()
    return ReplyStatus::OK;
  }
  void replyCallback(SearchResponse& response) override { unused(response); }

  // Release each retained response's non-shared arena, then the request arena. Invoked by the
  // RAII handle (or directly); the engine does not auto-call done() for LocalReq.
  void done() override {
    rootCalc.reset();  // calculator tree references op/collector state; drop before the arena
    for (auto* r : responses) {
      if (&r->arena != &this->SearchRequest::arena) releaseArena(&r->arena);
    }
    releaseArena(&this->SearchRequest::arena);
  }

  // --- request-level setters ---
  // The search waits (up to timeoutMs) until the collection serves `token`
  // or a later commit (a replica refreshes on it).
  LocalReq& minCommit(std::string_view token, uint64_t timeoutMs) {
    view.min_commit = build::arenaStr(mr, token);
    view.min_commit_timeout_ms = timeoutMs;
    return *this;
  }
  LocalReq& collection(std::string_view name) {
    view.collection = build::arenaStr(mr, name);
    return *this;
  }
  LocalReq& responseFormat(luxir::api::ResponseFormat f) {
    view.response_format = f;
    return *this;
  }
  LocalReq& profile(bool enabled = true) {
    view.profile = enabled;
    return *this;
  }
  ReqProto& rawRequest() { return view; }
  LocalReq& requestId(std::string_view id) {
    view.request_id = build::arenaStr(mr, id);
    return *this;
  }
  LocalReq& timeZone(std::string_view zone) {
    view.time_zone = build::arenaStr(mr, zone);
    SearchRequest::timeZone = resolveTimeZone(view.time_zone);
    timeZoneError = SearchRequest::timeZone
        ? std::string{} : timeZoneResolutionError(view.time_zone);
    return *this;
  }

  // --- top-level op builders (descend from the root) ---
  luxir::api::SearchOp& rawOp(std::string_view name) {
    auto* op = arenaNew<luxir::api::SearchOp>();
    appendOp(view.ops, name, op);
    return *op;
  }
  OpCursor& topDocs(std::string_view name = "q") { return rootCursor_.topDocs(name); }
  OpCursor& facet(std::string_view name, std::string_view field) { return rootCursor_.facet(name, field); }
  OpCursor& rangeFacet(std::string_view name, std::string_view field) { return rootCursor_.rangeFacet(name, field); }
  OpCursor& avg(std::string_view name, std::string_view field) { return rootCursor_.avg(name, field); }
  OpCursor& expr(std::string_view name, std::string_view expression) {
    return rootCursor_.expr(name, expression);
  }
  template <typename T>
  OpCursor& expr(std::string_view name, std::string_view expression,
                 std::string_view varName, T value) {
    return rootCursor_.expr(name, expression, varName, value);
  }
  OpCursor& sum(std::string_view name, std::string_view field) { return rootCursor_.sum(name, field); }
  OpCursor& min(std::string_view name, std::string_view field) { return rootCursor_.min(name, field); }
  OpCursor& max(std::string_view name, std::string_view field) { return rootCursor_.max(name, field); }

  LocalReq& execute(bool parallel = true) {
    engine.submit(*this, parallel ? -1 : 1);
    return *this;
  }

  LocalReq& execute(int32_t maxParallel) {
    engine.submit(*this, maxParallel);
    return *this;
  }

  LocalReq& execute(std::shared_ptr<IndexReader> view, bool parallel = true) {
    SearchRequest::reader = std::move(view);
    return execute(parallel);
  }

  // --- result inspection (reads go through the concrete classes' accessors) ---
  bool ok() const { return !responses.empty() && !hasError(responses[0]->proto); }
  std::string errorMsg() const { return responses.empty() ? "(no response)" : errorMessage(responses[0]->proto); }
  std::string errorCode() const { return responses.empty() ? "" : luxir::test::errorCode(responses[0]->proto); }
  ErrorKind errorKind() const {
    return responses.empty() || !responses[0]->proto.error ? ErrorKind::UNKNOWN
                                                            : (ErrorKind)responses[0]->proto.error->kind;
  }

  // Declared degradations (SearchResponse.warnings) ride on the final response.
  std::span<const luxir::api::Warning> respWarnings() const {
    return responses.empty() ? std::span<const luxir::api::Warning>{}
                             : responses.back()->proto.warnings;
  }
  bool hasWarning(std::string_view code) const {
    for (const auto& w : respWarnings()) {
      if (w.code == code) return true;
    }
    return false;
  }

  // The DocList for op `opName` in the first response, or null.
  const luxir::api::DocList* docList(std::string_view opName = "q") const {
    const luxir::api::Val* v = opVal(opName);
    return v ? v->docList() : nullptr;
  }
  // A scalar (e.g. avg/stats) op result. T is one of int64_t/double/float/bool/string_view.
  template <class T>
  T scalar(std::string_view opName) const {
    const luxir::api::Val* v = opVal(opName);
    assert(v != nullptr);
    return std::get<T>(v->kind);
  }
  std::vector<Doc> getDocs(std::string_view opName = "q") const {
    const auto* dl = docList(opName);
    return dl ? convertResultsToDocs(*dl) : std::vector<Doc>{};
  }
  // The op's documents from every streamed batch; getDocs() has only the first.
  std::vector<Doc> getAllDocs(std::string_view opName = "q") const {
    std::vector<Doc> docs;
    for (const auto* response : responses) {
      const auto* op = response->proto.ops.find(opName);
      const auto* dl = op ? (**op).docList() : nullptr;
      if (!dl) continue;
      auto batch = convertResultsToDocs(*dl);
      docs.insert(docs.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
    }
    return docs;
  }
  int64_t getMatchCount(std::string_view opName = "q") const {
    const auto* dl = docList(opName);
    return (dl && dl->found) ? *dl->found : 0;
  }

  // Compact textual dump for test-failure diagnostics.
  std::string toString() const {
    std::string ret = "Request id=" + std::string(view.request_id) + " ops=[";
    bool first = true;
    for (const auto& [name, op] : view.ops) { ret += (first ? "" : ","); ret += std::string(name); first = false; }
    ret += "]\n";
    for (size_t r = 0; r < responses.size(); r++) {
      const auto& resp = responses[r]->proto;
      ret += "  Response[" + std::to_string(r) + "]";
      if (resp.error) {
        ret += " error=\"" + std::string(resp.error->code) + ": " + std::string(resp.error->message) + "\"";
      }
      ret += std::string(" more=") + (resp.more ? "true" : "false") + "\n";
      for (const auto& [name, valPtr] : resp.ops) {
        ret += "    " + std::string(name) + " -> ";
        if (const auto* dl = valPtr->docList()) {
          ret += "DocList(found=" + (dl->found ? std::to_string(*dl->found) : std::string("unset"))
               + ", offset=" + std::to_string(dl->offset) + ", cols=[";
          bool fc = true;
          for (const auto& [cn, col] : dl->columns) { ret += (fc ? "" : ","); ret += std::string(cn); fc = false; }
          ret += "])\n";
        } else {
          ret += "kind#" + std::to_string(valPtr->kind.index()) + "\n";
        }
      }
    }
    return ret;
  }

private:
  static constexpr std::size_t OPS_CAP = 32;  // unused by realloc-grow path; kept for clarity
  std::deque<OpCursor> cursors_;              // stable storage for cursor refs
  OpCursor rootCursor_;                        // root (op-less) cursor; children go into view.ops

  // Arena-allocate (placement-new) a default T. All luxir::api types are trivially
  // destructible, so the arena is dropped without running dtors.
  template <class T>
  T* arenaNew() { return new (mr.allocate(sizeof(T), alignof(T))) T(); }

  // Append a SearchOp* into an ops map (realloc-grow: the builder doesn't know the count up
  // front, so grow the backing pair[] by one and copy the prior entries).
  void appendOp(OpsMap& m, std::string_view name, luxir::api::SearchOp* sub) {
    using Pair = std::pair<std::string_view, ::hpp_proto::indirect_view<luxir::api::SearchOp>>;
    auto old = m;
    Pair* a = build::allocArray(m, old.size() + 1, mr);
    for (std::size_t i = 0; i < old.size(); i++) a[i] = old[i];
    a[old.size()] = Pair{build::arenaStr(mr, name), {sub}};
  }
  OpCursor& pushCursor(OpCursor* parent, luxir::api::SearchOp* op, OpsMap* subOps) {
    return cursors_.emplace_back(OpCursor(this, parent, op, subOps));
  }

  // Append one arena-copied string to a span member (realloc-copy preserves prior entries).
  void appendStr(std::span<const std::string_view>& member, std::string_view s) {
    auto old = member;
    std::string_view* a = build::allocArray(member, old.size() + 1, mr);
    for (std::size_t i = 0; i < old.size(); i++) a[i] = old[i];
    a[old.size()] = build::arenaStr(mr, s);
  }
  void setStrs(std::span<const std::string_view>& member, std::initializer_list<std::string> strs) {
    std::string_view* a = build::allocArray(member, strs.size(), mr);
    std::size_t i = 0;
    for (const auto& s : strs) a[i++] = build::arenaStr(mr, s);
  }

  static std::string bytesToStr(::hpp_proto::bytes_view b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
  }

  const luxir::api::Val* opVal(std::string_view opName) const {
    if (responses.empty()) return nullptr;
    const auto* p = responses[0]->proto.ops.find(opName);  // const indirect_view<Val>* or null
    return p ? &**p : nullptr;
  }

  // Append one row-map value (or col_val slot) to doc.
  static void appendVal(Doc& doc, std::string_view name, const luxir::api::Val& val) {
    if (const auto* s = std::get_if<std::string_view>(&val.kind)) {
      doc.push_back({std::string(name), std::string(*s)});
    } else if (const auto* n = std::get_if<int64_t>(&val.kind)) {
      doc.push_back({std::string(name), *n});
    } else if (const auto* f = std::get_if<float>(&val.kind)) {
      doc.push_back({std::string(name), *f});
    } else if (const auto* d = std::get_if<double>(&val.kind)) {
      doc.push_back({std::string(name), *d});
    } else if (const auto* b = std::get_if<bool>(&val.kind)) {
      doc.push_back({std::string(name), *b});
    } else if (const auto* a = std::get_if<luxir::api::ArrStr>(&val.kind)) {
      std::vector<std::string> vals(a->v.begin(), a->v.end());
      doc.push_back({std::string(name), std::move(vals)});
    } else if (const auto* a = std::get_if<luxir::api::ArrInt>(&val.kind)) {
      std::vector<int64_t> vals(a->v.begin(), a->v.end());
      doc.push_back({std::string(name), std::move(vals)});
    } else if (const auto* a = std::get_if<luxir::api::ArrFloat>(&val.kind)) {
      std::vector<float> vals(a->v.begin(), a->v.end());
      doc.push_back({std::string(name), std::move(vals)});
    } else if (const auto* a = std::get_if<luxir::api::ArrDouble>(&val.kind)) {
      std::vector<double> vals(a->v.begin(), a->v.end());
      doc.push_back({std::string(name), std::move(vals)});
    } else if (const auto* v = std::get_if<luxir::api::Vector>(&val.kind)) {
      if (v->f32) {
        std::vector<float> vals(v->f32->v.begin(), v->f32->v.end());
        doc.push_back({std::string(name), std::move(vals)});
      }
    } else if (const auto* av = std::get_if<luxir::api::ArrVector>(&val.kind)) {
      std::vector<std::vector<float>> vals;
      for (const auto& vec : av->v) {
        if (vec.f32) vals.emplace_back(vec.f32->v.begin(), vec.f32->v.end());
      }
      doc.push_back({std::string(name), std::move(vals)});
    } else if (const auto* av = std::get_if<luxir::api::ArrVal>(&val.kind)) {
      if (!av->v.empty() && std::holds_alternative<bool>(av->v[0].kind)) {
        std::vector<bool> vals;
        for (const auto& elem : av->v) vals.push_back(std::get<bool>(elem.kind));
        doc.push_back({std::string(name), std::move(vals)});
        return;
      }
      // A list of double arrays (multi-valued GEO_POINT); other lists are not read.
      std::vector<std::vector<double>> vals;
      for (const auto& elem : av->v) {
        const auto* a = std::get_if<luxir::api::ArrDouble>(&elem.kind);
        if (a == nullptr) return;
        vals.emplace_back(a->v.begin(), a->v.end());
      }
      doc.push_back({std::string(name), std::move(vals)});
    }
  }

  // Convert a DocList result back to Doc rows: document i is the merge of
  // columns row i and docs[i], with per-column missing slots and absent row
  // keys skipped.  This is the reference client decode loop for the flat
  // columns+docs pair.
  static std::vector<Doc> convertResultsToDocs(const luxir::api::DocList& docs) {
    std::vector<Doc> results;
    size_t numDocs = (size_t)docs.row_count;

    // Column heights and docs alignment validate against the authoritative count.
    for (const auto& [fieldName, column] : docs.columns) {
      std::visit([&](const auto& col) {
        using C = std::decay_t<decltype(col)>;
        if constexpr (!std::is_same_v<C, std::monostate>) {
          assert(col.v.size() == numDocs && "DocList column height != row_count");
          (void)col;
        }
      }, column.kind);
      (void)fieldName;
    }
    assert(docs.docs.empty() || docs.docs.size() == numDocs);

    if (numDocs == 0) return results;
    results.resize(numDocs);

    for (const auto& [fieldName, column] : docs.columns) {
      if (fieldName == "_score_") continue;
      for (size_t i = 0; i < numDocs; i++) {
        if (const auto* c = std::get_if<luxir::api::ColStr>(&column.kind)) {
          if (i < c->v.size() && c->v[i] != c->missing_val) results[i].push_back({std::string(fieldName), std::string(c->v[i])});
        } else if (const auto* c = std::get_if<luxir::api::ColInt>(&column.kind)) {
          if (i < c->v.size() && c->v[i] != c->missing_val) results[i].push_back({std::string(fieldName), (int64_t)c->v[i]});
        } else if (const auto* c = std::get_if<luxir::api::ColFloat>(&column.kind)) {
          if (i < c->v.size() && c->v[i] != c->missing_val) results[i].push_back({std::string(fieldName), c->v[i]});
        } else if (const auto* c = std::get_if<luxir::api::ColDouble>(&column.kind)) {
          if (i < c->v.size() && c->v[i] != c->missing_val) results[i].push_back({std::string(fieldName), c->v[i]});
        } else if (const auto* c = std::get_if<luxir::api::ArrArrStr>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].v.empty()) {
            std::vector<std::string> vals;
            for (const auto& s : c->v[i].v) vals.emplace_back(s);
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        } else if (const auto* c = std::get_if<luxir::api::ArrArrInt>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].v.empty()) {
            std::vector<int64_t> vals(c->v[i].v.begin(), c->v[i].v.end());
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        } else if (const auto* c = std::get_if<luxir::api::ArrArrFloat>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].v.empty()) {
            std::vector<float> vals(c->v[i].v.begin(), c->v[i].v.end());
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        } else if (const auto* c = std::get_if<luxir::api::ArrArrDouble>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].v.empty()) {
            std::vector<double> vals(c->v[i].v.begin(), c->v[i].v.end());
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        } else if (const auto* c = std::get_if<luxir::api::ColVal>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].isNull()) appendVal(results[i], fieldName, c->v[i]);
        } else if (const auto* c = std::get_if<luxir::api::ColVector>(&column.kind)) {
          if (i < c->v.size() && c->v[i].f32) {
            std::vector<float> vals(c->v[i].f32->v.begin(), c->v[i].f32->v.end());
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        } else if (const auto* c = std::get_if<luxir::api::MultiVector>(&column.kind)) {
          if (i < c->v.size() && !c->v[i].v.empty()) {
            std::vector<std::vector<float>> vals;
            for (const auto& vec : c->v[i].v) {
              if (vec.f32) vals.emplace_back(vec.f32->v.begin(), vec.f32->v.end());
            }
            results[i].push_back({std::string(fieldName), std::move(vals)});
          }
        }
      }
    }

    // Merge the row side: docs[i] holds document i's fields not in columns.
    for (size_t i = 0; i < docs.docs.size(); i++) {
      for (const auto& [name, valPtr] : docs.docs[i].fields) {
        if (name == "_score_") continue;  // parity with the _score_ column skip above
        appendVal(results[i], name, *valPtr);
      }
    }
    return results;
  }
};

// ---- OpCursor method definitions (LocalReq is now complete) ----

inline luxir::api::TopDocs& OpCursor::asTopDocs() {
  assert(op_ != nullptr && std::holds_alternative<luxir::api::TopDocs>(op_->kind));
  return std::get<luxir::api::TopDocs>(op_->kind);
}
inline luxir::api::Query& OpCursor::getOrCreateQuery() {
  auto& td = asTopDocs();
  if (!td.query.has_value()) td.query = req_->arenaNew<luxir::api::Query>();
  return *const_cast<luxir::api::Query*>(&*td.query);
}
inline luxir::api::Query& OpCursor::rawQuery() { return getOrCreateQuery(); }
inline std::pmr::memory_resource& OpCursor::mr() { return req_->mr; }

inline OpCursor& OpCursor::topDocs(std::string_view name) {
  auto* sub = req_->arenaNew<luxir::api::SearchOp>();
  req_->appendOp(*subOps_, name, sub);
  auto& td = sub->kind.emplace<luxir::api::TopDocs>();
  return req_->pushCursor(this, sub, &td.ops);
}
inline OpCursor& OpCursor::facet(std::string_view name, std::string_view field) {
  auto* sub = req_->arenaNew<luxir::api::SearchOp>();
  req_->appendOp(*subOps_, name, sub);
  auto& f = sub->kind.emplace<luxir::api::FieldFacet>();
  f.field = build::arenaStr(req_->mr, field);
  return req_->pushCursor(this, sub, &f.ops);
}
inline OpCursor& OpCursor::rangeFacet(std::string_view name, std::string_view field) {
  auto* sub = req_->arenaNew<luxir::api::SearchOp>();
  req_->appendOp(*subOps_, name, sub);
  auto& f = sub->kind.emplace<luxir::api::RangeFacet>();
  f.field = build::arenaStr(req_->mr, field);
  return req_->pushCursor(this, sub, &f.ops);
}
inline OpCursor& OpCursor::avg(std::string_view name, std::string_view field) {
  return aggregateExpr(name, "avg", field);
}
inline OpCursor& OpCursor::sum(std::string_view name, std::string_view field) {
  return aggregateExpr(name, "sum", field);
}
inline OpCursor& OpCursor::min(std::string_view name, std::string_view field) {
  return aggregateExpr(name, "min", field);
}
inline OpCursor& OpCursor::max(std::string_view name, std::string_view field) {
  return aggregateExpr(name, "max", field);
}
inline OpCursor& OpCursor::expr(std::string_view name,
                                std::string_view expression) {
  auto* sub = req_->arenaNew<luxir::api::SearchOp>();
  req_->appendOp(*subOps_, name, sub);
  auto& expr = sub->kind.emplace<luxir::api::ExprOp>();
  expr.expr = build::arenaStr(req_->mr, expression);
  return *this;
}
template <typename T>
inline OpCursor& OpCursor::expr(std::string_view name,
                                std::string_view expression,
                                std::string_view varName, T value) {
  static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, double>);
  auto* sub = req_->arenaNew<luxir::api::SearchOp>();
  req_->appendOp(*subOps_, name, sub);
  auto& expr = sub->kind.emplace<luxir::api::ExprOp>();
  expr.expr = build::arenaStr(req_->mr, expression);
  auto* variable = build::mapSlot<luxir::api::Val>(
      expr.vars, 1, varName, req_->mr);
  variable->kind = value;
  return *this;
}
inline OpCursor& OpCursor::aggregateExpr(std::string_view name,
                                         std::string_view fn,
                                         std::string_view field) {
  std::string expression;
  expression.reserve(fn.size() + field.size() + 2);
  expression.append(fn).append("(").append(field).append(")");
  return expr(name, expression);
}

inline OpCursor& OpCursor::allQuery() { getOrCreateQuery().kind = true; return *this; }  // the `all` arm
inline OpCursor& OpCursor::existsQuery(std::string_view field) {
  auto& e = getOrCreateQuery().kind.emplace<luxir::api::ExistsQuery>();
  e.field = build::arenaStr(req_->mr, field);
  return *this;
}
inline OpCursor& OpCursor::matchQuery(std::string_view field, std::string_view value) {
  auto& q = getOrCreateQuery();
  auto& m = std::holds_alternative<luxir::api::Match>(q.kind)
            ? std::get<luxir::api::Match>(q.kind)
            : q.kind.emplace<luxir::api::Match>();
  m.field = build::arenaStr(req_->mr, field);
  auto* v = req_->arenaNew<luxir::api::Val>();
  v->kind = build::arenaStr(req_->mr, value);
  m.val = v;
  return *this;
}
inline OpCursor& OpCursor::matchQuery(std::string_view field, std::string_view value, luxir::api::Match_::Operator op) {
  matchQuery(field, value);
  std::get<luxir::api::Match>(getOrCreateQuery().kind).operator_ = op;
  return *this;
}
inline OpCursor& OpCursor::filter(
    const luxir::api::Query& query,
    std::initializer_list<std::string_view> exceptOps) {
  auto& td = asTopDocs();
  auto old = td.filter;
  auto* a = build::allocArray(td.filter, old.size() + 1, req_->mr);
  std::copy(old.begin(), old.end(), a);
  auto& filter = a[old.size()];
  auto* q = req_->arenaNew<luxir::api::Query>();
  *q = query;  // shallow copy; members are arena-backed
  filter.query = q;
  auto* except = build::allocArray(filter.except_ops, exceptOps.size(), req_->mr);
  size_t i = 0;
  for (std::string_view op : exceptOps) {
    except[i++] = build::arenaStr(req_->mr, op);
  }
  return *this;
}
inline OpCursor& OpCursor::matchFilter(std::string_view field, std::string_view value) {
  luxir::api::Query q;
  auto& m = q.kind.emplace<luxir::api::Match>();
  m.field = build::arenaStr(req_->mr, field);
  auto* v = req_->arenaNew<luxir::api::Val>();
  v->kind = build::arenaStr(req_->mr, value);
  m.val = v;
  return filter(q);
}
inline OpCursor& OpCursor::simpleQuery(std::string_view q, std::initializer_list<std::string> fieldNames,
                                       std::initializer_list<std::string_view> names) {
  auto& s = getOrCreateQuery().kind.emplace<luxir::api::SimpleQuery>();
  s.q = build::arenaStr(req_->mr, q);
  auto* arr = build::allocArray(s.fields, fieldNames.size(), req_->mr);
  for (const auto& f : fieldNames) {
    [[maybe_unused]] bool valid =  // name or name^weight
        luxir::api::splitWeightedField(build::arenaStr(req_->mr, f), arr->field, arr->weight);
    assert(valid);
    arr++;
  }
  auto* qualifier = build::allocArray(s.qualifiers, names.size(), req_->mr);
  for (auto name : names) (qualifier++)->first = build::arenaStr(req_->mr, name);
  return *this;
}
inline OpCursor& OpCursor::exprQuery(std::string_view q) {
  auto& e = getOrCreateQuery().kind.emplace<luxir::api::ExprQuery>();
  e.q = build::arenaStr(req_->mr, q);
  return *this;
}
inline OpCursor& OpCursor::prefixQuery(std::string_view field, std::string_view prefix,
                                       int maxExpansions) {
  auto& p = getOrCreateQuery().kind.emplace<luxir::api::PrefixQuery>();
  p.field = build::arenaStr(req_->mr, field);
  p.prefix = build::arenaStr(req_->mr, prefix);
  p.max_expansions = maxExpansions;
  return *this;
}
inline OpCursor& OpCursor::wildcardQuery(std::string_view field, std::string_view pattern) {
  auto& w = getOrCreateQuery().kind.emplace<luxir::api::WildcardQuery>();
  w.field = build::arenaStr(req_->mr, field);
  w.pattern = build::arenaStr(req_->mr, pattern);
  return *this;
}
inline OpCursor& OpCursor::regexQuery(std::string_view field, std::string_view pattern) {
  auto& r = getOrCreateQuery().kind.emplace<luxir::api::RegexQuery>();
  r.field = build::arenaStr(req_->mr, field);
  r.pattern = build::arenaStr(req_->mr, pattern);
  return *this;
}
inline OpCursor& OpCursor::fuzzyQuery(std::string_view field, std::string_view term,
                                      int maxEdits, int prefixLength, int maxExpansions) {
  auto& f = getOrCreateQuery().kind.emplace<luxir::api::FuzzyQuery>();
  f.field = build::arenaStr(req_->mr, field);
  f.term = build::arenaStr(req_->mr, term);
  if (maxEdits >= 0) f.max_edits = maxEdits;
  if (prefixLength >= 0) f.prefix_length = prefixLength;
  if (maxExpansions > 0) f.max_expansions = maxExpansions;
  return *this;
}
inline OpCursor& OpCursor::phraseQuery(std::string_view field, std::initializer_list<std::string> words) {
  auto& p = getOrCreateQuery().kind.emplace<luxir::api::PhraseQuery>();
  p.field = build::arenaStr(req_->mr, field);
  req_->setStrs(p.words, words);
  return *this;
}
inline OpCursor& OpCursor::phraseText(std::string_view field, std::string_view text) {
  auto& p = getOrCreateQuery().kind.emplace<luxir::api::PhraseQuery>();
  p.field = build::arenaStr(req_->mr, field);
  p.text = build::arenaStr(req_->mr, text);
  return *this;
}
inline OpCursor& OpCursor::phraseTerms(std::string_view field, std::initializer_list<std::string> terms) {
  auto& p = getOrCreateQuery().kind.emplace<luxir::api::PhraseQuery>();
  p.field = build::arenaStr(req_->mr, field);
  req_->setStrs(p.terms, terms);
  return *this;
}
inline OpCursor& OpCursor::fields(std::initializer_list<std::string> fieldNames) {
  auto& td = asTopDocs();
  for (const auto& f : fieldNames) req_->appendStr(td.fields, f);
  return *this;
}
inline OpCursor& OpCursor::fields(std::span<const std::string> fieldNames) {
  auto& td = asTopDocs();
  for (const auto& f : fieldNames) req_->appendStr(td.fields, f);
  return *this;
}
inline OpCursor& OpCursor::batchSize(int32_t n) { asTopDocs().batch_size = n; return *this; }
inline OpCursor& OpCursor::countLimit(int64_t n) { asTopDocs().count_limit = n; return *this; }
inline OpCursor& OpCursor::getScores(bool v) { asTopDocs().get_scores = v; return *this; }
inline OpCursor& OpCursor::minScore(float v) { asTopDocs().min_score = v; return *this; }
inline OpCursor& OpCursor::matchedQueries(bool scores) {
  auto* matched = req_->arenaNew<luxir::api::MatchedQueries>();
  matched->scores = scores;
  if (auto* td = std::get_if<luxir::api::TopDocs>(&op_->kind)) td->matched_queries = matched;
  else std::get<luxir::api::Fusion>(op_->kind).matched_queries = matched;
  return *this;
}
inline OpCursor& OpCursor::documentFormat(luxir::api::DocFormat v) { asTopDocs().document_format = v; return *this; }

inline OpCursor& OpCursor::limit(int64_t n) {
  if (auto* td = std::get_if<luxir::api::TopDocs>(&op_->kind)) td->limit = n;
  else if (auto* f = std::get_if<luxir::api::Fusion>(&op_->kind)) f->limit = n;
  else if (auto* f = std::get_if<luxir::api::FieldFacet>(&op_->kind)) f->limit = n;
  else assert(false && "limit() on an op without a limit field");
  return *this;
}
inline OpCursor& OpCursor::offset(int64_t n) {
  if (auto* td = std::get_if<luxir::api::TopDocs>(&op_->kind)) td->offset = n;
  else if (auto* f = std::get_if<luxir::api::Fusion>(&op_->kind)) f->offset = n;
  else assert(false && "offset() on an op without an offset field");
  return *this;
}
inline OpCursor& OpCursor::mincount(int64_t n) {
  if (auto* f = std::get_if<luxir::api::FieldFacet>(&op_->kind)) f->mincount = n;
  else if (auto* r = std::get_if<luxir::api::RangeFacet>(&op_->kind)) r->mincount = n;
  else assert(false && "mincount() on a non-facet op");
  return *this;
}
inline OpCursor& OpCursor::range(int64_t start, int64_t end, int64_t gap) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  auto* startVal = req_->arenaNew<luxir::api::Val>();
  auto* endVal = req_->arenaNew<luxir::api::Val>();
  startVal->kind = start;
  endVal->kind = end;
  r.start = startVal;
  r.end = endVal;
  r.gap_kind.emplace<luxir::api::Val>().kind = gap;
  return *this;
}
inline OpCursor& OpCursor::rangeFp(double start, double end, double gap) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  auto* startVal = req_->arenaNew<luxir::api::Val>();
  auto* endVal = req_->arenaNew<luxir::api::Val>();
  startVal->kind = start;
  endVal->kind = end;
  r.start = startVal;
  r.end = endVal;
  r.gap_kind.emplace<luxir::api::Val>().kind = gap;
  return *this;
}
inline OpCursor& OpCursor::range(
    std::string_view start, std::string_view end, int64_t gap) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  auto* startVal = req_->arenaNew<luxir::api::Val>();
  auto* endVal = req_->arenaNew<luxir::api::Val>();
  startVal->kind = build::arenaStr(req_->mr, start);
  endVal->kind = build::arenaStr(req_->mr, end);
  r.start = startVal;
  r.end = endVal;
  r.gap_kind.emplace<luxir::api::Val>().kind = gap;
  return *this;
}
inline OpCursor& OpCursor::rangeData(int64_t gap, std::optional<int64_t> origin,
                                     std::optional<int64_t> start, std::optional<int64_t> end) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  r.bounds = luxir::api::RangeFacet_::Bounds::DATA;
  r.gap_kind.emplace<luxir::api::Val>().kind = gap;
  auto set = [&](auto& slot, std::optional<int64_t> v) {
    if (!v) return;
    auto* val = req_->arenaNew<luxir::api::Val>();
    val->kind = *v;
    slot = val;
  };
  set(r.origin, origin);
  set(r.start, start);
  set(r.end, end);
  return *this;
}
inline OpCursor& OpCursor::rangeDataFp(double gap) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  r.bounds = luxir::api::RangeFacet_::Bounds::DATA;
  r.gap_kind.emplace<luxir::api::Val>().kind = gap;
  return *this;
}
inline OpCursor& OpCursor::rangeDataCalendar(int32_t n, luxir::api::CalendarGap_::Unit unit,
                                             std::string_view timeZone) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  r.bounds = luxir::api::RangeFacet_::Bounds::DATA;
  auto& gap = r.gap_kind.emplace<luxir::api::CalendarGap>();
  gap.n = n;
  gap.unit = unit;
  r.time_zone = build::arenaStr(req_->mr, timeZone);
  return *this;
}
inline OpCursor& OpCursor::calendarRange(
    std::string_view start, std::string_view end, int32_t n,
    luxir::api::CalendarGap_::Unit unit, std::string_view timeZone) {
  auto& r = std::get<luxir::api::RangeFacet>(op_->kind);
  auto* startVal = req_->arenaNew<luxir::api::Val>();
  auto* endVal = req_->arenaNew<luxir::api::Val>();
  startVal->kind = build::arenaStr(req_->mr, start);
  endVal->kind = build::arenaStr(req_->mr, end);
  r.start = startVal;
  r.end = endVal;
  auto& gap = r.gap_kind.emplace<luxir::api::CalendarGap>();
  gap.n = n;
  gap.unit = unit;
  r.time_zone = build::arenaStr(req_->mr, timeZone);
  return *this;
}

// RAII owner: destruction calls done(), releasing the request arena and every retained
// response arena. Use: `auto req = localReq(engine); req->topDocs(...)...; req->execute();`
class LocalReqHandle {
  LocalReq* p_;
public:
  explicit LocalReqHandle(LocalReq* p) : p_(p) {}
  LocalReqHandle(LocalReqHandle&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  LocalReqHandle(const LocalReqHandle&) = delete;
  LocalReqHandle& operator=(const LocalReqHandle&) = delete;
  ~LocalReqHandle() { if (p_) p_->done(); }
  LocalReq* operator->() const { return p_; }
  LocalReq& operator*() const { return *p_; }
  LocalReq* get() const { return p_; }
};

inline LocalReqHandle localReq(SearchEngine& engine) { return LocalReqHandle(LocalReq::create(engine)); }

} // namespace luxir::test

// Assert/expect the request succeeded (first response present + no error), dumping the
// request/response on failure. Works for a LocalReqHandle or a LocalReq*.
#define ASSERT_OK(req) ASSERT_TRUE((req)->ok()) << (req)->toString()
#define EXPECT_OK(req) EXPECT_TRUE((req)->ok()) << (req)->toString()
