// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <string>

#include "luxir/index/Inverter.h"
#include "luxir/util/Signal.h"
#include "test/LuxirTest.h"
#include "test/TestIndex.h"

using namespace luxir;
using namespace luxir::test;

// Inverter::memSize() must account for RAM held OUTSIDE the inverter's pool -
// the heap term-hash tables, IdHandler's private idPool, and string-column
// RAMFiles - via the extraRamBytes counter handlers bump at their allocation
// sites. Without this, memSize()==pool.size() badly under-counts a real load.
class InverterMemSizeTest : public LuxirTest {};

TEST_F(InverterMemSizeTest, numberAppendFailureAbortsInverter) {
  for (auto name : {"value_i", "value_is"}) {
    SCOPED_TRACE(name);
    TestIndex index;
    auto& inverter = index.getInverter();
    auto& handler = inverter.getIndexHandler(name);
    // Three singleton runs use the inline presence bytes. The next gap
    // moves presence into the pool after the fourth value was written.
    for (int32_t doc : {0, 2, 4}) {
      inverter.setDoc(doc);
      handler.index(inverter, int64_t(7));
    }
    inverter.setDoc(6);
    inverter.pool.alloc(inverter.pool.spaceLeft());
    Signal::listen("memPoolNextBuffer", [&](void* pool, void*, void*) -> void* {
      if (pool == &inverter.pool) throw std::length_error("injected pool limit");
      return nullptr;
    });
    auto reset = scope_guard([] { Signal::unlisten("memPoolNextBuffer"); });
    EXPECT_THROW(handler.index(inverter, int64_t(8)), std::length_error);
    EXPECT_TRUE(inverter.failed());
  }
}

// A text field's term-hash table lives on the heap (outside inverter.pool);
// indexing many distinct terms must grow extraRamBytes and lift memSize above
// pool.size().
TEST_F(InverterMemSizeTest, textTermHashAccounted) {
  TestIndex idx;
  TestField f(idx, "foo_w");
  f.startIndexing();
  Inverter& inv = idx.getInverter();
  ASSERT_EQ(0u, inv.extraRamBytes);
  ASSERT_EQ(inv.pool.size() + inv.versionRuns.allocatedBytes(), inv.memSize());

  for (int i = 0; i < 4000; i++) {
    f.add(i, "term" + std::to_string(i) + " shared common words here");
  }

  EXPECT_GT(inv.extraRamBytes, 0u) << "term-hash table not accounted";
  EXPECT_GT(inv.memSize(), inv.pool.size());
  auto staged = (size_t)inv.stagedRamBytes.load(std::memory_order_relaxed);
  EXPECT_EQ(inv.pool.size() + inv.extraRamBytes + inv.versionRuns.allocatedBytes() + staged, inv.memSize());
}

// IdHandler owns a private idPool (not inverter.pool); indexing many ids must
// grow extraRamBytes even though almost nothing lands in inverter.pool.
TEST_F(InverterMemSizeTest, idPoolAccounted) {
  TestIndex idx;
  TestField f(idx, "id");
  f.startIndexing();
  Inverter& inv = idx.getInverter();

  size_t before = inv.extraRamBytes;
  for (int i = 0; i < 4000; i++) {
    f.add(i, "id" + std::to_string(i));
  }

  EXPECT_GT(inv.extraRamBytes, before) << "IdHandler idPool not accounted";
}

// A string column stores its values in a RAMFile outside inverter.pool.
TEST_F(InverterMemSizeTest, strColumnRamFileAccounted) {
  TestIndex idx;
  TestField f(idx, "foo_sc");  // _sc suffix = string column
  f.startIndexing();
  Inverter& inv = idx.getInverter();

  size_t before = inv.extraRamBytes;
  for (int i = 0; i < 4000; i++) {
    f.add(i, "column value payload number " + std::to_string(i));
  }

  EXPECT_GT(inv.extraRamBytes, before) << "string-column RAMFile not accounted";
}

// memSize grows monotonically as more docs are indexed (sanity: the counter
// tracks growth, not just a one-time bump).
TEST_F(InverterMemSizeTest, growsMonotonically) {
  TestIndex idx;
  TestField f(idx, "foo_w");
  f.startIndexing();
  Inverter& inv = idx.getInverter();

  size_t prev = inv.memSize();
  for (int batch = 0; batch < 5; batch++) {
    for (int i = 0; i < 2000; i++) {
      int docid = batch * 2000 + i;
      f.add(docid, "distinct" + std::to_string(docid) + " and some shared words");
    }
    size_t now = inv.memSize();
    EXPECT_GE(now, prev) << "memSize shrank at batch " << batch;
    prev = now;
  }
}
