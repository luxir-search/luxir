// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/search/Reranker.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/query/ReadDeclarer.h"
#include <condition_variable>
#include <numeric>

namespace luxir {
void Reranker::declareReads(ReadDeclarer& reads) const { reads.undeclaredOwner(); }
RerankerRegistry& RerankerRegistry::global() { static RerankerRegistry registry; return registry; }
void RerankerRegistry::add(std::string name, Maker maker) {
  if (frozen) throw std::logic_error("reranker registry is frozen");
  if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos)
    throw std::invalid_argument("invalid reranker name: " + name);
  if (!maker || !makers.emplace(name, std::move(maker)).second)
    throw std::invalid_argument("invalid or duplicate reranker: " + name);
}
std::vector<RerankPlan> RerankerRegistry::make(std::span<const api::RerankStage> specs, DecoratorContext& context) const {
  if (specs.size() > 16) throw RequestError("rerank supports at most 16 stages");
  std::vector<RerankPlan> result;
  std::set<std::string, std::less<>> columns;
  for (const auto& spec : specs) {
    auto found = makers.find(spec.name);
    if (found == makers.end()) throw RequestError("unknown reranker '" + std::string(spec.name) + "'");
    int window = spec.window.value_or(100), timeout = spec.timeout_ms.value_or(1000);
    if (window < 1 || window > 10000) throw RequestError("rerank.window must be in 1..10000");
    if (timeout < 1 || timeout > 60000) throw RequestError("rerank.timeout_ms must be in 1..60000");
    if (!spec.on_error.empty() && spec.on_error != "fail" && spec.on_error != "skip")
      throw RequestError("rerank.on_error must be fail or skip");
    if (!spec.score_column.empty() && (spec.score_column == "_score_" || spec.score_column == "_version_"
        || !columns.insert(std::string(spec.score_column)).second)) throw RequestError("invalid or duplicate rerank score_column");
    ParamReader params("rerank '" + std::string(spec.name) + "'", spec.params);
    auto scorer = found->second(context, params);
    params.rejectUnknown();
    if (!scorer) throw std::logic_error("reranker maker returned null");
    std::vector<std::string> declared;
    for (auto name : scorer->columnNames()) {
      if (name.empty() || name == "_score_" || name == "_version_" || !columns.insert(std::string(name)).second)
        throw RequestError("invalid or duplicate rerank column");
      declared.emplace_back(name);
    }
    result.push_back({std::move(scorer), std::string(spec.name), window, timeout,
                      spec.on_error == "skip", std::string(spec.score_column), std::move(declared)});
  }
  return result;
}

RerankedList::RerankedList(SearchRequest& req)
    : resource(req.memoryTracker, "ranked list", "rerank"), hits(&resource) {}

RerankedList::~RerankedList() = default;

void RerankedList::run(SearchRequest& req, std::span<const RerankPlan> stages) {
  for (const auto& stage : stages) {
    size_t n = std::min(hits.size(), (size_t)stage.window);
    auto missingColumns = [&] {
      auto add = [&](std::string_view name) {
        std::string_view owned;
        { std::lock_guard lock(req.mutex); owned = api::build::arenaStr(req.requestPool, name); }
        columns.push_back({owned, [](int64_t, api::Val&, std::pmr::memory_resource&) {}});
      };
      for (const auto& name : stage.columns) add(name);
      if (!stage.scoreColumn.empty()) add(stage.scoreColumn);
    };
    if (n == 0) { missingColumns(); continue; }
    // Only this independent state is captured by completion. No reader,
    // calculator, memory tracker or arena may survive via a late callback.
    struct Pending {
      std::mutex mutex;
      std::condition_variable changed;
      bool finished = false;
      bool closed = false;
      std::chrono::steady_clock::time_point completedAt;
      RerankResult result;
      std::exception_ptr error;
    };
    auto pending = std::make_shared<Pending>();
    std::stop_source stop;
    std::stop_callback cancellation(req.waitCancellation.get_token(), [&] {
      stop.request_stop();
      pending->changed.notify_all();
    });
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(stage.timeoutMs);
    auto close = scope_guard([&]() noexcept {
      { std::lock_guard lock(pending->mutex); pending->closed = true; }
      stop.request_stop();
    });
    if (stop.stop_requested() || oneapi::tbb::is_current_task_group_canceling())
      throw RequestError("rerank cancelled");
    try {
      stage.scorer->start(std::span<const RerankHit>(hits).first(n), stop.get_token(),
          [pending](RerankResult result, std::exception_ptr error) {
            std::lock_guard lock(pending->mutex);
            if (pending->closed || pending->finished) return;
            pending->result = std::move(result);
            pending->error = error;
            pending->completedAt = std::chrono::steady_clock::now();
            pending->finished = true;
            pending->changed.notify_all();
          });
      std::unique_lock lock(pending->mutex);
      while (!pending->finished && !stop.stop_requested()) {
        auto wake = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(10));
        pending->changed.wait_until(lock, wake);
        if (oneapi::tbb::is_current_task_group_canceling()) break;
        if (std::chrono::steady_clock::now() >= deadline) break;
      }
      pending->closed = true;
      if (stop.stop_requested() || oneapi::tbb::is_current_task_group_canceling())
        throw RequestError("rerank cancelled");
      if (!pending->finished || pending->completedAt >= deadline)
        throw RequestError("rerank stage timed out");
      if (pending->error) std::rethrow_exception(pending->error);
      auto result = std::move(pending->result);
      lock.unlock();
      if (result.scores.size() != n || std::ranges::any_of(result.scores, [](float s) { return !std::isfinite(s); }))
        throw RequestError("reranker must return one finite score per input hit");
      std::pmr::vector<size_t> order(&resource);
      if (result.order.empty()) {
        order.resize(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
          if (result.scores[a] != result.scores[b]) return result.scores[a] > result.scores[b];
          return hits[a].firstRank < hits[b].firstRank;
        });
      } else {
        if (result.order.size() != n) throw RequestError("reranker order must be a permutation of the window");
        std::pmr::vector<uint8_t> seen(n, 0, &resource);
        for (size_t index : result.order) {
          if (index >= n || seen[index]++) throw RequestError("reranker order must be a permutation of the window");
        }
        order.assign(result.order.begin(), result.order.end());
      }
      for (const auto& column : result.columns) {
        if (std::ranges::find(stage.columns, column.name) == stage.columns.end())
          throw RequestError("reranker returned an undeclared column");
      }
      for (const auto& name : stage.columns) {
        if (std::ranges::none_of(result.columns, [&](const auto& column) { return column.name == name; }))
          result.columns.push_back({name, [](size_t, api::Val&, std::pmr::memory_resource&) {}});
      }
      if (!stage.scoreColumn.empty()) {
        auto scores = std::make_shared<std::pmr::vector<float>>(&resource);
        scores->assign(result.scores.begin(), result.scores.end());
        result.columns.push_back({stage.scoreColumn, [scores](size_t i, api::Val& out, std::pmr::memory_resource&) {
          out.kind = (*scores)[i];
        }});
      }
      std::set<std::string_view> names;
      for (const auto& column : columns) names.insert(column.name);
      for (const auto& column : result.columns) {
        if (column.name.empty() || column.name == "_score_" || column.name == "_version_" || !column.value
            || !names.insert(column.name).second) throw RequestError("invalid or duplicate rerank column");
      }
      // Build all outputs before changing either the list or its columns.
      auto inputByRank = std::make_shared<std::pmr::vector<size_t>>(&resource);
      if (!result.columns.empty()) {
        inputByRank->resize(hits.size(), SIZE_MAX);
        for (size_t i = 0; i < n; ++i) (*inputByRank)[hits[i].firstRank] = i;
      }
      std::vector<ExtraColumn> extra;
      for (auto& column : result.columns) {
        // The output list and these names live through paused emission.
        std::string_view name;
        { std::lock_guard guard(req.mutex); name = api::build::arenaStr(req.requestPool, column.name); }
        extra.push_back({name, [this, inputByRank, value = std::move(column.value)](int64_t i, api::Val& out, std::pmr::memory_resource& mr) {
          size_t input = (*inputByRank)[hits[(size_t)i].firstRank];
          if (input != SIZE_MAX) value(input, out, mr);
        }});
      }
      std::pmr::vector<RerankHit> head(&resource);
      head.reserve(n);
      for (size_t i : order) { auto hit = hits[i]; hit.score = result.scores[i]; head.push_back(hit); }
      columns.reserve(columns.size() + extra.size());
      for (auto& column : extra) columns.push_back(std::move(column));
      std::copy(head.begin(), head.end(), hits.begin());
    } catch (const std::exception& e) {
      if (!stage.skip || stop.stop_requested() || oneapi::tbb::is_current_task_group_canceling()) throw;
      missingColumns();
      req.warnOnce("rerank_skipped", "rerank '" + stage.name + "': " + e.what());
    }
  }
}
} // namespace luxir
