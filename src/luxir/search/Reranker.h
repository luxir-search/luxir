// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include <stop_token>
#include "luxir/search/HitDecorator.h"
#include "luxir/search/Collector.h"
#include "luxir/search/RequestMemTracker.h"

namespace luxir {
class ReadDeclarer;
struct ExtraColumn;

struct RerankHit {
  segdoc doc;
  float score;
  float firstScore;
  size_t firstRank;
};

// Values are indexed by the input window's position. Closures must own their
// backing data; strings/arrays written to out must use the supplied resource.
struct RerankColumn {
  std::string name;
  std::function<void(size_t, api::Val&, std::pmr::memory_resource&)> value;
};
struct RerankResult {
  std::vector<float> scores;
  // Optional permutation of input positions. Empty sorts scores descending,
  // breaking ties on first-phase rank. An explicit order supports listwise models.
  std::vector<size_t> order;
  std::vector<RerankColumn> columns;
};

class Reranker {
public:
  using Completion = std::function<void(RerankResult, std::exception_ptr)>;
  virtual ~Reranker() = default;
  // Fixed output names, borrowed only while the maker result is validated.
  virtual std::span<const std::string_view> columnNames() const { return {}; }
  // Same logical/binding phases as decorators. Called once before execution.
  virtual void declareReads(ReadDeclarer& reads) const;
  virtual void bind(std::span<const HitDecorator::QuerySource> sources) { unused(sources); }
  // May be called concurrently for separate facet buckets. Do not retain hits,
  // request-owned objects or readers in asynchronous work: copy required data
  // before returning. Async start must return promptly and must not schedule
  // completion on the waiting request's task group. Completion owns no request
  // references and remains safe after timeout, cancellation and request teardown.
  // Synchronous implementations cooperate with stop; they cannot be preempted.
  virtual void start(std::span<const RerankHit> hits, std::stop_token stop,
                     Completion done) const = 0;
};

struct RerankPlan {
  std::shared_ptr<Reranker> scorer;
  std::string name;
  int32_t window;
  int32_t timeoutMs;
  bool skip;
  std::string scoreColumn;
  std::vector<std::string> columns;
};
class RerankerRegistry {
public:
  using Maker = std::function<std::shared_ptr<Reranker>(DecoratorContext&, const ParamReader&)>;
private:
  std::map<std::string, Maker, std::less<>> makers;
  bool frozen = false;
public:
  static RerankerRegistry& global();
  void add(std::string name, Maker maker);
  void freeze() { frozen = true; }
  std::vector<RerankPlan> make(std::span<const api::RerankStage> specs, DecoratorContext& context) const;
};

// Per-calculator output, retained through streaming emission. The resource
// accounts candidate and ordering buffers against the request memory breaker.
class RerankedList {
public:
  RequestMemResource resource;
  std::pmr::vector<RerankHit> hits;
  std::vector<ExtraColumn> columns;
  explicit RerankedList(SearchRequest& req);
  ~RerankedList();
  void run(SearchRequest& req, std::span<const RerankPlan> stages);
};
} // namespace luxir
