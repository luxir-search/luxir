// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Maximal marginal relevance over a vector field (Carbonell and Goldstein,
// SIGIR 1998): a greedy order in which each next hit maximizes
//   lambda * relevance - (1 - lambda) * (similarity to the closest hit picked)
// Relevance is the incoming score, min-max scaled over the window. Hits keep
// their incoming scores; the objective is available as the _mmr_ column. After
// k picks (default: the whole window) the rest follow in their incoming order.

#include <faiss/utils/distances.h>

#include <numeric>

#include "luxir/query/FieldResolver.h"
#include "luxir/query/ParseContext.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/search/Reranker.h"

namespace {

using namespace luxir;

class MmrReranker final : public Reranker {
  std::string field;
  VectorFieldType::Metric metric;
  float lambda;
  size_t k;

  // One window's vectors as floats, row i for hit i. Hits without a vector
  // have present[i] = 0 and are similar to nothing.
  struct Vectors {
    size_t dims = 0;
    std::pmr::vector<float> data;
    std::pmr::vector<uint8_t> present;
    const float* row(size_t i) const { return data.data() + i * dims; }
  };

  void load(const RerankWindow& window, Vectors& out) const {
    readCandidateVectors(window, field,
        [&](const VectorReader& column) {
          if (column.multiValued()) throw RequestError("mmr: field '" + field + "' is multi-valued");
          if (out.dims == 0) {
            out.dims = (size_t)column.dims();
            out.data.resize(window.hits.size() * out.dims);
          }
          if ((size_t)column.dims() != out.dims) throw RequestError("mmr: field '" + field + "' has segments of different dims");
        },
        [&](const VectorReader& column, uint32_t hit, int64_t first, int64_t) {
          float* row = out.data.data() + hit * out.dims;
          column.decodeAtRank(first, row);
          if (metric == VectorFieldType::METRIC_COSINE) faiss::fvec_renorm_L2(out.dims, 1, row);
          out.present[hit] = 1;
        });
  }

public:
  MmrReranker(RerankContext& context, const ParamReader& params)
      : lambda((float)params.getDouble("lambda", 0.7)), k((size_t)std::max<int64_t>(0, params.getInt("k", 0))) {
    auto name = params.getString("field");
    if (name.empty()) throw RequestError("mmr: field is required");
    const auto& target = context.parse.fields.resolve(name, OpClass::SEARCH);
    if (target.fieldType->type() != FieldType::VECTOR) throw RequestError("mmr: field '" + std::string(name) + "' is not a vector field");
    metric = ((const VectorFieldType*)target.fieldType)->metric();
    if (metric == VectorFieldType::METRIC_NONE || metric == VectorFieldType::METRIC_HAMMING)
      throw RequestError("mmr: field '" + std::string(name) + "' needs an l2, ip or cosine metric");
    field = target.physicalName;
    if (!(lambda >= 0 && lambda <= 1)) throw RequestError("mmr: lambda must be in 0..1");
  }

  bool listwise() const override { return true; }

  std::span<const std::string_view> columnNames() const override {
    static constexpr std::string_view names[] = {"_mmr_"};
    return names;
  }

  void rerank(const RerankWindow& window, RerankOutput& out) const override {
    size_t n = window.hits.size(), picks = k ? std::min(k, n) : n;
    RequestMemResource resource(window.memory, "mmr", "rerank");
    Vectors vectors{0, std::pmr::vector<float>(&resource), std::pmr::vector<uint8_t>(n, 0, &resource)};
    load(window, vectors);

    auto [low, high] = std::ranges::minmax(window.hits, {}, &RerankHit::score);
    float range = high.score - low.score;
    std::vector<float> relevance(n), closest(n, 0.0f), objective(n);
    for (size_t i = 0; i < n; i++) relevance[i] = range > 0 ? (window.hits[i].score - low.score) / range : 1.0f;

    bool compared = false;
    std::vector<uint32_t> rest(n);  // in incoming order, so ties keep it
    std::iota(rest.begin(), rest.end(), 0);
    for (size_t pick = 0; pick < picks; pick++) {
      window.check();
      size_t best = 0;
      float bestValue = -std::numeric_limits<float>::infinity();
      for (size_t at = 0; at < rest.size(); at++) {
        size_t i = rest[at];
        float value = lambda * relevance[i] - (1 - lambda) * closest[i];
        if (value > bestValue) { best = at; bestValue = value; }
      }
      uint32_t chosen = rest[best];
      objective[chosen] = bestValue;
      out.order.push_back(chosen);
      rest.erase(rest.begin() + (ptrdiff_t)best);
      if (!vectors.present[chosen] || pick + 1 == picks) continue;
      for (size_t i : rest) {
        if (!vectors.present[i]) continue;
        float similarity = metric == VectorFieldType::METRIC_L2
            ? 1.0f / (1.0f + faiss::fvec_L2sqr(vectors.row(chosen), vectors.row(i), vectors.dims))
            : faiss::fvec_inner_product(vectors.row(chosen), vectors.row(i), vectors.dims);
        closest[i] = compared ? std::max(closest[i], similarity) : similarity;
      }
      compared = true;
    }
    std::vector<uint8_t> selected(n, 0);
    for (size_t i : out.order) selected[i] = 1;
    out.order.insert(out.order.end(), rest.begin(), rest.end());
    out.columns.push_back({"_mmr_",
        [objective = std::move(objective), selected = std::move(selected)](size_t i, api::Val& value, std::pmr::memory_resource&) {
          if (selected[i]) value.kind = objective[i];
        }});
  }
};

} // namespace

void registerMmrReranker(RerankerRegistry& registry) {
  registry.add("example_mmr", [](RerankContext& context, const ParamReader& params) {
    return std::make_shared<MmrReranker>(context, params);
  });
}
