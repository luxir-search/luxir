// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/Schema.h"

namespace luxir::test {

inline void enableValueEnds(Schema& schema, std::string_view field) {
  dynamic_cast<TextFieldType&>(*schema.getFieldTypeEx(field)).endpos = true;
}

inline std::vector<std::vector<int64_t>> readValueEnds(PostingsReader& postings, const DecodedFieldRecord& field) {
  IntColReader ends(postings, field, *field.valueEnds());
  IntColReader::BulkValues values(ends);
  std::vector<std::vector<int64_t>> rows(postings.maxDoc());
  for (int32_t doc = 0; doc < postings.maxDoc(); ++doc) {
    int64_t rank = ends.docsReader().rankOf(doc);
    if (rank < 0) continue;
    auto [first, last] = ends.multiValued() ? ends.getStartEndValueRank((int32_t)rank) : std::pair{rank, rank + 1};
    for (auto i = first; i < last; ++i) rows[doc].push_back(values.valueAt(i));
  }
  return rows;
}

inline void expectTextParity(PostingsReader& a, const DecodedFieldRecord& x,
                             PostingsReader& b, const DecodedFieldRecord& y) {
  EXPECT_EQ(x.indexedTotals(), y.indexedTotals());
  ASSERT_EQ(bool(x.dictionaryBounds()), bool(y.dictionaryBounds()));
  if (x.dictionaryBounds()) {
    EXPECT_EQ(*x.dictionaryBounds(), *y.dictionaryBounds());
  }
  ASSERT_EQ(bool(x.norms()), bool(y.norms()));
  NormsReader nx(a, x), ny(b, y);
  NormsReader::Iterator ix(nx), iy(ny);
  for (int doc = ix.next(); doc != NormsReader::ENDDOC; doc = ix.next()) {
    ASSERT_EQ(doc, iy.next());
    if (x.norms()) {
      EXPECT_EQ(ix.value(), iy.value());
    }
  }
  EXPECT_EQ(NormsReader::ENDDOC, iy.next());

  MemPool pool;
  TermsEnum tx(pool, a, x), ty(pool, b, y);
  while (tx.nextTerm()) {
    ASSERT_TRUE(ty.nextTerm());
    ASSERT_EQ(tx.term(), ty.term());
    EXPECT_EQ(tx.docFreq(), ty.docFreq());
    EXPECT_EQ(tx.totalTermFreq(), ty.totalTermFreq());
    DocsPosEnum dx(tx), dy(ty);
    PosEnum px(dx), py(dy);
    for (int doc = dx.nextDoc(); doc != DocsEnumMeta::END; doc = dx.nextDoc()) {
      ASSERT_EQ(doc, dy.nextDoc());
      ASSERT_EQ(dx.termFreq(), dy.termFreq());
      px.startPositions();
      py.startPositions();
      for (int i = 0; i < dx.termFreq(); ++i) EXPECT_EQ(px.nextPosition(), py.nextPosition());
    }
    EXPECT_EQ(DocsEnumMeta::END, dy.nextDoc());
  }
  EXPECT_FALSE(ty.nextTerm());
}

} // namespace luxir::test
