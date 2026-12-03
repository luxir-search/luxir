// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/search/Reranker.h"
#include <thread>
#include <condition_variable>

namespace {
std::mutex lateMutex;
std::condition_variable lateReady;
std::vector<luxir::Reranker::Completion> late;
class ExampleReranker : public luxir::Reranker {
public:
  std::string mode;
  bool bound = false;
  std::span<const std::string_view> columnNames() const override {
    static constexpr std::string_view names[] = {"feature"};
    return mode == "column" || mode == "throw_column" ? std::span<const std::string_view>(names) : std::span<const std::string_view>{};
  }
  void declareReads(luxir::ReadDeclarer&) const override {}
  void bind(std::span<const luxir::HitDecorator::QuerySource>) override { bound = true; }
  void start(std::span<const luxir::RerankHit> hits, std::stop_token,
             Completion done) const override {
    if (!bound) throw std::logic_error("reranker was not bound");
    if (mode == "throw" || mode == "throw_column") throw luxir::RequestError("example failure");
    if (mode == "never") return;
    if (mode == "late") {
      std::lock_guard lock(lateMutex);
      late.push_back(std::move(done));
      lateReady.notify_all();
      return;
    }
    luxir::RerankResult result;
    for (size_t i = 0; i < hits.size(); ++i) {
      result.scores.push_back(mode == "tie" ? 1.0f : mode == "keep" ? hits[i].score : (float)i);
    }
    if (mode == "bad_score") result.scores.clear();
    if (mode == "bad_order") result.order.assign(hits.size(), 0);
    if (mode == "permutation") {
      for (size_t i = hits.size(); i > 0; --i) result.order.push_back(i - 1);
      std::fill(result.scores.begin(), result.scores.end(), 1.0f);
    }
    if (mode == "column") {
      result.columns.push_back({"feature", [](size_t i, luxir::api::Val& out, std::pmr::memory_resource&) {
        out.kind = (int64_t)i;
      }});
    }
    if (mode == "async") {
      std::thread([done = std::move(done), result = std::move(result)]() mutable {
        done(std::move(result), {});
      }).detach();
    } else {
      done(std::move(result), {});
      // A second completion must have no effect.
      done({}, std::make_exception_ptr(luxir::RequestError("duplicate completion")));
    }
  }
};
}
bool waitForLateReranker() {
  std::unique_lock lock(lateMutex);
  return lateReady.wait_for(lock, std::chrono::seconds(3), [] { return !late.empty(); });
}
void completeLateRerankers() {
  std::vector<luxir::Reranker::Completion> callbacks;
  { std::lock_guard lock(lateMutex); callbacks.swap(late); }
  for (auto& callback : callbacks) callback({}, {});
}
void registerExampleReranker(luxir::RerankerRegistry& registry) {
  registry.add("example_rank", [](luxir::DecoratorContext&, const luxir::ParamReader& params) {
    auto scorer = std::make_shared<ExampleReranker>();
    scorer->mode = params.getString("mode", "reverse");
    return scorer;
  });
}
