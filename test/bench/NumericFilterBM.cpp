// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Whole requests that filter on numeric columns without an index, by how the
// column's blocks store their values:
//   plain_i    uniform over 4096                         (packed, no exceptions)
//   latency_i  the same with 1 value in 256 far above    (patched)
//   spiky_i    the same with 1 value in 34 far above     (patched, near the limit)
//   waves_i    runs of 8192 docs around 0 or a million, 1 value in 256 far
//              above: half the leaves are outside a range (patched)
//   latency_is two such values per doc                   (patched, multivalued)
//   cents_d    two decimals                              (scaled decimals)
//   amount_d   the same with 1 value in 256 irrational   (with exceptions)
//   mixed_d    the same with 1 value in 5 irrational     (many exceptions)
//   code_i     8 status codes                            (dictionary)
//   tenant_i   uniform over 200                          (packed, 8 bits)
//   shard_i    uniform over 50000                        (packed, 16 bits)
//   account_i  uniform over a billion                    (packed, 30 bits)
// term_s holds r10, r100 or r1000 in one doc of 10, 100 or 1000.

#include <cmath>
#include <random>
#include <string>
#include <string_view>

#include "bench/luxir_bench.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

struct NumericFilterFixture {
  static constexpr std::string_view collectionName = "numeric_filter_bm";
  CollectionHelper helper{collectionName};
  int32_t numDocs = unit_tests ? 20'000 : 2'000'000;

  NumericFilterFixture() {
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    auto& inv = writer->obtainInverter();
    std::mt19937_64 random(77);
    auto one = [&](uint64_t n) { return random() % n == 0; };
    auto value = [&](uint64_t outliers) {
      return (int64_t)(one(outliers) ? 1'000'000'000 + random() % 1'000'000'000 : random() % 4096);
    };
    auto decimal = [&](uint64_t irrationals) {
      uint64_t cents = random() % 100'000;
      return one(irrationals) ? std::sqrt((double)(2 + 3 * cents)) : (double)cents / 100;
    };
    auto& term = inv.getIndexHandler("term_s");
    auto& plain = inv.getIndexHandler("plain_i");
    auto& latency = inv.getIndexHandler("latency_i");
    auto& spiky = inv.getIndexHandler("spiky_i");
    auto& waves = inv.getIndexHandler("waves_i");
    auto& latencies = inv.getIndexHandler("latency_is");
    auto& cents = inv.getIndexHandler("cents_d");
    auto& amount = inv.getIndexHandler("amount_d");
    auto& mixed = inv.getIndexHandler("mixed_d");
    auto& code = inv.getIndexHandler("code_i");
    auto& tenant = inv.getIndexHandler("tenant_i");
    auto& shard = inv.getIndexHandler("shard_i");
    auto& account = inv.getIndexHandler("account_i");
    for (int32_t doc = 0; doc < numDocs; doc++) {
      inv.startDoc();
      term.index(inv, std::string_view(one(1000) ? "r1000" : one(100) ? "r100" : one(10) ? "r10" : "rest"));
      plain.index(inv, value(UINT64_MAX));
      latency.index(inv, value(256));
      spiky.index(inv, value(34));
      waves.index(inv, value(256) + (doc / 8192 % 2 != 0 ? 1'000'000 : 0));
      int64_t pair[] = {value(256), value(256)};
      latencies.index(inv, std::span<const int64_t>(pair));
      cents.index(inv, coerce::scalarVal(decimal(UINT64_MAX)));
      amount.index(inv, coerce::scalarVal(decimal(256)));
      mixed.index(inv, coerce::scalarVal(decimal(5)));
      constexpr int64_t CODES[] = {200, 201, 204, 301, 304, 404, 500, 503};
      code.index(inv, CODES[random() % 8]);
      tenant.index(inv, (int64_t)(random() % 200));
      shard.index(inv, (int64_t)(random() % 50'000));
      account.index(inv, (int64_t)(random() % 1'000'000'000));
      inv.finishDoc();
    }
    writer->releaseInverter(inv, true);
    helper.commit();
  }

  // Built once and never destroyed: the node it lives on shuts down first.
  static NumericFilterFixture& get() {
    static NumericFilterFixture* fixture = new NumericFilterFixture();
    return *fixture;
  }
};

// Counts the matches of `query`, or with `top` also takes the first 10.
void BM_NumericFilter(benchmark::State& state, const std::string& query, bool top = false) {
  auto& fixture = NumericFilterFixture::get();
  std::string json = "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":" + std::string(top ? "10" : "0")
      + (top ? "" : ",\"count_limit\":-1") + ",\"query\":\"" + query + "\"}}}}";
  int64_t matches = 0;
  for (auto _ : state) {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.collectionName);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    matches = req->docList("q")->found.value_or(0);
  }
  state.counters["matches"] = (double)matches;
  state.SetItemsProcessed((int64_t)state.iterations() * fixture.numDocs);
}

#define NUMERIC_FILTER(name, query)                                                                \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericFilter, name##_count, query);                                  \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericFilter, name##_top10, query, true);                            \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericFilter, name##_and10, std::string("+term_s:r10 +") + query);   \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericFilter, name##_and100, std::string("+term_s:r100 +") + query); \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericFilter, name##_and1000, std::string("+term_s:r1000 +") + query)

NUMERIC_FILTER(plain, "plain_i:[1000 TO 2499]");
NUMERIC_FILTER(latency, "latency_i:[1000 TO 2499]");
// Exceptions alone, then all but the exceptions.
NUMERIC_FILTER(latency_tail, "latency_i:[5000 TO *]");
NUMERIC_FILTER(latency_body, "latency_i:[* TO 5000]");
NUMERIC_FILTER(spiky, "spiky_i:[1000 TO 2499]");
NUMERIC_FILTER(waves, "waves_i:[1000 TO 2499]");
NUMERIC_FILTER(latencies, "latency_is:[1000 TO 2499]");
NUMERIC_FILTER(cents, "cents_d:[250 TO 600]");
NUMERIC_FILTER(amount, "amount_d:[250 TO 600]");
NUMERIC_FILTER(mixed, "mixed_d:[250 TO 600]");

// `n` members spread over [0, span).
std::string setQuery(std::string_view field, int64_t n, int64_t span) {
  std::string query = std::string(field) + ":=(";
  for (int64_t i = 0; i < n; i++) query += (i ? ", " : "") + std::to_string(span / n * i + 7 * i % 5);
  return query + ")";
}

NUMERIC_FILTER(code_any2, "code_i:=(404, 500)");
NUMERIC_FILTER(code_any4, "code_i:=(201, 301, 404, 503)");
NUMERIC_FILTER(tenant_adjacent, "tenant_i:=(101, 102, 103)");
NUMERIC_FILTER(tenant_any4, setQuery("tenant_i", 4, 200));
NUMERIC_FILTER(tenant_any16, setQuery("tenant_i", 16, 200));
NUMERIC_FILTER(tenant_any64, setQuery("tenant_i", 64, 200));
NUMERIC_FILTER(shard_any4, setQuery("shard_i", 4, 50'000));
NUMERIC_FILTER(shard_any64, setQuery("shard_i", 64, 50'000));
NUMERIC_FILTER(shard_narrow, setQuery("shard_i", 16, 2'000));
NUMERIC_FILTER(account_any4, setQuery("account_i", 4, 1'000'000'000));
NUMERIC_FILTER(account_any64, setQuery("account_i", 64, 1'000'000'000));

} // namespace
