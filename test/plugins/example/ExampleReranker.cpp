// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// A scoring reranker whose `mode` picks a result, valid or not, for tests.

#include <latch>

#include "luxir/util/ParamReader.h"
#include "luxir/search/Reranker.h"

std::latch* exampleRerankerEntered = nullptr;  // counted down by mode "spin"

namespace {

using namespace luxir;

class ExampleReranker final : public Reranker {
  std::string mode;
  bool bound = false;

public:
  explicit ExampleReranker(std::string mode) : mode(std::move(mode)) {}

  bool listwise() const override { return mode == "reverse" || mode == "bad_order"; }

  std::span<const std::string_view> columnNames() const override {
    static constexpr std::string_view names[] = {"_position"};
    return names;
  }

  void bind(std::span<const HitDecorator::QuerySource>) override { bound = true; }

  void rerank(const RerankWindow& window, RerankOutput& out) const override {
    if (!bound) throw std::logic_error("reranker was not bound");
    size_t n = window.hits.size();
    if (mode == "throw") throw RequestError("example failure");
    if (mode == "spin") {
      exampleRerankerEntered->count_down();
      for (;;) window.check();
    }
    for (size_t i = 0; i < n; i++) {
      if (mode == "position") out.scores[i] = (float)i;
      else if (mode == "tie") out.scores[i] = 1;
      else if (mode == "odd" && i % 2) out.scores[i] = 1;  // the others have no score
      else if (mode == "infinite") out.scores[i] = std::numeric_limits<float>::infinity();
      else if (mode == "reverse") out.order.push_back((uint32_t)(n - 1 - i));
      else if (mode == "bad_order") out.order.push_back(0);
    }
    out.columns.push_back({mode == "bad_column" ? "other" : "_position",
        [](size_t i, api::Val& value, std::pmr::memory_resource&) { value.kind = (int64_t)i; }});
  }
};

} // namespace

void registerExampleReranker(RerankerRegistry& registry) {
  registry.add("example_rank", [](RerankContext&, const ParamReader& params) {
    return std::make_shared<ExampleReranker>(std::string(params.getString("mode", "position")));
  });
}
