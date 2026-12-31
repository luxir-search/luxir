// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <vector>

#include "luxir/query/MatchCounts.h"
#include "luxir/search/MatchKeys.h"
#include "luxir/search/SortField.h"

namespace luxir {

// Sorts by neighboring match keys, whose counts are compared as one number.
class MatchKeyComparator final : public FieldComparator, public FieldComparator::KeyBatch {
  MatchCursor cursor;
  int64_t mask;
  bool descending;
  std::vector<int64_t> values;  // by slot
  segdoc lastDoc = {-1, -1};
  int64_t lastKey = 0;

  int64_t keyOf(int64_t cost) const { return descending ? ~(cost & mask) : cost & mask; }

  int64_t keyAt(segdoc doc) {
    if (doc != lastDoc) {
      int32_t docid = doc.docId();
      int64_t cost;
      cursor.read({&docid, 1}, {&cost, 1});
      lastKey = keyOf(cost);
      lastDoc = doc;
    }
    return lastKey;
  }

  static int order(int64_t a, int64_t b) { return (a > b) - (a < b); }

public:
  MatchKeyComparator(const MatchOrder& by, bool descending)
      : FieldComparator({}), cursor(by.keys->getCounts(), by.finest), mask(by.mask), descending(descending) {}

  void setSegment(const IndexReader::Segment& segment) override {
    cursor.setSegment(segment.ord);
    lastDoc = {-1, -1};
  }

  FieldComparator::KeyBatch* keyBatch() override { return this; }

  void gatherKeys(std::span<const int32_t> docs, std::span<int64_t> keys) override {
    cursor.read(docs, keys);
    for (auto& key : keys.first(docs.size())) key = keyOf(key);
  }

  void growSlots(int32_t capacity) override {
    if ((size_t)capacity <= values.size()) return;
    values.resize((size_t)capacity);
    slotKeys = values;
  }

  int compareBottom(int32_t bottomSlot, segdoc, segdoc newDoc) override {
    return order(values[(size_t)bottomSlot], keyAt(newDoc));
  }

  int compare(int32_t slotA, segdoc, int32_t slotB, segdoc) override {
    return order(values[(size_t)slotA], values[(size_t)slotB]);
  }

  int compare(int32_t slotA, segdoc, FieldComparator& other, int32_t slotB, segdoc) override {
    return order(values[(size_t)slotA], static_cast<MatchKeyComparator&>(other).values[(size_t)slotB]);
  }

  void copy(int32_t slot, segdoc doc) override { values[(size_t)slot] = keyAt(doc); }

  void copy(int32_t slot, FieldComparator& other, int32_t otherSlot, segdoc) override {
    values[(size_t)slot] = static_cast<MatchKeyComparator&>(other).values[(size_t)otherSlot];
  }
};

} // namespace luxir
