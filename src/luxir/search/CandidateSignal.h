// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/query/Query.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/search/Collector.h"
#include "luxir/search/HitDecorator.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/RequestControl.h"
#include "luxir/value/ValueExprParser.h"

namespace luxir {

class ReadDeclarer;

// One hit of a reranking window.
struct RerankHit {
  segdoc doc;
  float score;         // coming into the stage
  float firstScore;    // of the first phase
  uint32_t firstRank;  // 0-based position in the first phase
  // False when the previous stage gave the hit no score: `score` is then an
  // older one, on another scale, and expressions read it as missing.
  bool scored = true;
};

// The window's hits of one segment, documents ascending; hits[i] is the
// position in the window of docs[i].
struct CandidateRun {
  int32_t segment;
  std::span<const int32_t> docs;
  std::span<const uint32_t> hits;
};

// What one fusion source said about the hits, indexed by RerankHit::firstRank.
// NaN where the source did not return the hit, and raw also for a source that
// ranks by a field.
struct RerankSource {
  std::string_view name;
  std::pmr::vector<float> raw;
  std::pmr::vector<float> normalized;  // what fusion combined
  std::pmr::vector<float> rank;        // 1-based
};

// The hits a stage works on, valid during the call.
struct RerankWindow {
  IndexReader& view;  // the list's own view: segments and columns are its
  std::span<const RerankHit> hits;
  std::span<const CandidateRun> runs;
  std::span<const RerankSource> sources;  // of a fusion list, else empty
  RequestControl& control;
  RequestMemTracker& memory;

  // Throws RequestInterrupted when the request was cancelled or timed out.
  // Call it in long loops: nothing else can interrupt a stage.
  void check() const;
};

// A number per hit of a window: a query's score, a vector similarity.
class CandidateSignal {
public:
  virtual ~CandidateSignal() = default;
  virtual void declareReads(ReadDeclarer&) const {}
  // Once, serially, before execution.
  virtual void bind(Query::Context&) {}
  // out[i] is the value of window.hits[i], NaN for none. May run concurrently
  // for separate facet buckets.
  virtual void eval(const RerankWindow& window, std::span<float> out) const = 0;
};

// A value expression over a window. Beside columns it reads:
//   score, _score   the score coming into the stage
//   _first, _rank   the first-phase score, the 1-based position in the window
//   <source>, raw(<source>), rank(<source>)   for a fusion list
//   the names the caller adds
// and normalize(x) and window_rank(x) (see ValueInputs).
class WindowProgram {
  ValueInputs inputs;
  size_t standard = 0;  // names before the caller's
  const ValueProgram* program = nullptr;

  void evalOne(const ValueProgram& program, const RerankWindow& window,
               std::span<const float> table, std::span<float> out) const;

public:
  using Vars = api::map_view<std::string_view, ::hpp_proto::indirect_view<api::Val>>;
  WindowProgram(std::string_view expression, Vars vars, std::span<const std::string> names,
                std::span<const std::string_view> sources, ParseContext& parse);
  // columns[i] holds the values of the i-th added name, one per hit. A missing
  // result is NaN; one outside the float range throws.
  void eval(const RerankWindow& window, std::span<const std::span<const float>> columns,
            std::span<float> out) const;
};

// Given to a stage's maker in the logical phase; valid during that call. A
// signal made here is declared and bound by the engine.
struct RerankContext {
  SearchRequest& req;
  ParseContext& parse;
  IndexReader& view;
  Query::PlanningContext& planning;
  // The list's original ranking queries, one per fusion source.
  std::span<const DecoratorContext::QuerySource> queries;
  std::span<const std::string_view> sources;  // of a fusion list, else empty
  std::vector<std::shared_ptr<CandidateSignal>> signals = {};

  // The score of each hit under a query it need not match. Rejects queries
  // that select within their domain (kNN) or need a pass over the index.
  std::shared_ptr<CandidateSignal> querySignal(const api::Query& query);
  std::shared_ptr<CandidateSignal> phraseSignal(const api::PhraseRerank& phrase);
  // Exact similarity to a query vector, higher is closer.
  std::shared_ptr<CandidateSignal> vectorSignal(std::string_view field, std::span<const float> query);
  std::shared_ptr<const WindowProgram> program(std::string_view expression, WindowProgram::Vars vars,
                                               std::span<const std::string> names = {});

private:
  std::shared_ptr<CandidateSignal> add(std::shared_ptr<CandidateSignal> signal);
  std::shared_ptr<CandidateSignal> querySignal(Query& query);
};

// Reads the window's stored vectors of a physical field, a segment at a time.
// `segment` runs once per segment that has the field. `vectors` runs per hit
// with a vector, with the value ranks [first, last) to pass to the reader's
// rowAtRank() or decodeAtRank(); a row is valid until the next read. On cached
// storage rows are read ahead in rounds of bounded size.
void readCandidateVectors(
    const RerankWindow& window, std::string_view field,
    const std::function<void(const VectorReader&)>& segment,
    const std::function<void(const VectorReader&, uint32_t hit, int64_t first, int64_t last)>& vectors);

} // namespace luxir
