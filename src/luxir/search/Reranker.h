// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "luxir/search/CandidateSignal.h"

namespace luxir {

struct ExtraColumn;

// A stage's result. A stage writes its own memory only: the runner validates
// everything before it changes the list.
struct RerankOutput {
  // One score per hit of the window, NaN (as passed in) for none. For a
  // listwise stage they only feed score_column.
  std::span<float> scores;
  // Listwise stages: the window's positions in their new order, each once.
  std::vector<uint32_t> order;
  // Values of declared columns: value(i, out, mr) sets the value of hit i of
  // the window and allocates from mr. Called while results are written, after
  // rerank() returned, so it must own what it reads.
  struct Column {
    std::string_view name;
    std::function<void(size_t i, api::Val& out, std::pmr::memory_resource& mr)> value;
  };
  std::vector<Column> columns;
};

// Rescores or reorders the head of a ranked list (TopDocs.rerank,
// Fusion.rerank). It runs on a search worker, so it is for CPU work: one that
// waits on a remote service would hold the worker for as long.
class Reranker {
public:
  virtual ~Reranker() = default;

  // True when the stage returns an order instead of scores.
  virtual bool listwise() const { return false; }
  // The largest window the stage accepts.
  virtual int32_t maxWindow() const { return MAX_WINDOW; }
  // Columns the stage can return, fixed once made. An underscore prefix
  // avoids clashes with field names.
  virtual std::span<const std::string_view> columnNames() const { return {}; }
  // Once, serially, before execution, with the list's original ranking
  // queries; see HitDecorator::bind.
  virtual void bind(std::span<const HitDecorator::QuerySource> sources) { unused(sources); }

  // May run concurrently for separate facet buckets. An exception fails the
  // request or, with on_error skip, leaves the list as it was.
  virtual void rerank(const RerankWindow& window, RerankOutput& out) const = 0;

  static constexpr int32_t MAX_WINDOW = 10'000;
};

class RerankerRegistry {
public:
  using Maker = std::function<std::shared_ptr<Reranker>(RerankContext&, const ParamReader&)>;

private:
  std::map<std::string, Maker, std::less<>> makers;
  bool frozen = false;

public:
  static RerankerRegistry& global();
  void add(std::string name, Maker maker);
  const Maker* find(std::string_view name) const;
  void freeze() { frozen = true; }
};

// The parsed stages of one ranked list.
class RerankPlan {
  struct Stage {
    std::shared_ptr<Reranker> reranker;
    std::vector<std::shared_ptr<CandidateSignal>> signals;
    std::shared_ptr<const WindowProgram> combine;
    std::string name;
    int32_t window;
    bool skip;
    std::string scoreColumn;
  };
  std::vector<Stage> stages;

  friend class RerankedList;

public:
  static RerankPlan parse(std::span<const api::RerankStage> specs, RerankContext& context);

  bool empty() const { return stages.empty(); }
  int32_t window() const { return stages.empty() ? 0 : stages.front().window; }
  bool hasColumn(std::string_view name) const;
  void declareReads(ReadDeclarer& reads) const;
  // `planning` is the context the stages were parsed with.
  void bind(std::span<const HitDecorator::QuerySource> sources, Query::PlanningContext& planning) const;
  // Estimated memory a list of `depth` hits retains until it is emitted.
  size_t residentBytes(int64_t depth, size_t sources) const;
};

// The reranked head of one ranked list, retained until it has been emitted.
class RerankedList {
  RequestMemResource resource;

  void runStage(SearchRequest& req, IndexReader& view, const RerankPlan::Stage& stage, size_t n);
  void addColumn(std::string_view name,
                 std::function<void(size_t, api::Val&, std::pmr::memory_resource&)> value,
                 std::shared_ptr<const std::pmr::vector<uint32_t>> inputs);

public:
  std::pmr::vector<RerankHit> hits;
  std::vector<RerankSource> sources;
  std::vector<ExtraColumn> columns;

  explicit RerankedList(SearchRequest& req);
  ~RerankedList();
  void add(segdoc doc, float score) { hits.push_back({doc, score, score, (uint32_t)hits.size()}); }
  RerankSource& addSource(std::string_view name, size_t depth);
  // Runs the stages that can affect rows from `offset` on.
  void run(SearchRequest& req, IndexReader& view, const RerankPlan& plan, int64_t offset);
};

} // namespace luxir
