// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/search/OrdMap.h"
#include "luxir/store/OperationReadScope.h"
#include "test/BenchmarkReadIndex.h"
#include "test/CollectionHelper.h"

namespace luxir::test {
namespace {

void BM_OrdMapBuild(benchmark::State& state) {
  constexpr int segments = 5;
  auto perSegment = unit_tests ? 200 : 200'000;
  CollectionHelper collection("ord_map_build_bm");
  collection.clear();
  setBenchmarkSnapshotSchema(collection.collection());
  auto writer = collection.getIndexWriter();
  writer->setMergeFactor(1000);
  for (int seg = 0; seg < segments; ++seg) {
    auto& inverter = writer->obtainInverter();
    auto& id = inverter.getIndexHandler("id");
    auto& name = inverter.getIndexHandler("name_s");
    for (int i = 0; i < perSegment; ++i) {
      // Interleave the segments in global ordinal order.
      auto value = std::format("{:07}", i * segments + seg);
      inverter.startDoc();
      id.index(inverter, value);
      name.index(inverter, value);
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter, true);
    collection.commit();
  }

  BenchmarkReadIndex index(*writer);
  auto& reader = *index.reader();
  if (reader.segments().size() != segments) {
    state.SkipWithError("ordinal fixture needs five segments");
    return;
  }
  auto fields = reader.field("name_s");
  for (auto _ : state) {
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto map = OrdMap::build(fields, reader);
    benchmark::DoNotOptimize(map);
  }
  state.SetItemsProcessed(state.iterations() * segments * perSegment);
}

LUXIR_BENCHMARK(BM_OrdMapBuild);

} // namespace
} // namespace luxir::test
