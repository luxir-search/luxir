// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/value/ValueCounts.h"

#include <array>
#include <bit>
#include <algorithm>
#include <limits>
#include <string_view>
#include <vector>

#include "luxir/search/DocSet.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {

namespace {

// The largest encoded value of a FLOAT or DOUBLE column that is not NaN:
// writers canonicalize NaN, which then encodes above +Inf.
int64_t largestNumber(FieldType::Type columnType) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  return columnType == FieldType::FLOAT ? (int64_t)floatToSortableInt32((float)inf)
                                        : doubleToSortableInt64(inf);
}

// A point seek per document beats a walk of every document holding a value
// when the documents to seek are this many times fewer.
constexpr int64_t SEEK_RATIO = 16;

// Distinct keys among one document's values. Arrays are short, so each key
// is compared with the distinct ones seen before it; a long array sorts a copy.
template <typename Key, typename Read>
int64_t distinctKeys(int64_t first, int64_t end, Read&& read) {
  constexpr int64_t PAIRWISE_KEYS = 16;
  if (end - first <= PAIRWISE_KEYS) {
    std::array<Key, PAIRWISE_KEYS> seen;
    int64_t distinct = 0;
    for (int64_t rank = first; rank < end; rank++) {
      Key key = read(rank);
      bool repeat = false;
      for (int64_t i = 0; i < distinct; i++) repeat |= seen[(size_t)i] == key;
      if (!repeat) seen[(size_t)distinct++] = key;
    }
    return distinct;
  }
  std::vector<Key> keys;
  keys.reserve((size_t)(end - first));
  for (int64_t rank = first; rank < end; rank++) keys.push_back(read(rank));
  std::sort(keys.begin(), keys.end());
  return std::unique(keys.begin(), keys.end()) - keys.begin();
}

} // namespace

int64_t BoundValueCounts::distinctValues(int64_t first, int64_t end) const {
  if (end - first < 2) return end - first;
  if (ords != nullptr) {
    return distinctKeys<int32_t>(first, end, [&](int64_t rank) { return ords->valueAt(rank); });
  }
  assert(strings != nullptr);
  return distinctKeys<std::string_view>(first, end, [&](int64_t rank) { return strings->valueAt(rank); });
}

int64_t BoundValueCounts::countExact(int32_t docid) {
  // count() of the column: a missing value counts 0, NaN included.
  ValueResult input = exact->evalNode(node, docid, 0.0f);
  if (!input.valid) return 0;
  if (!valueArray(input.type)) return 1;
  int64_t present = 0;
  for (int64_t i = 0; i < input.array.size; i++) {
    present += exact->evalArrayElement(input.array, i).valid;
  }
  return present;
}

int64_t BoundValueCounts::countSlow(int32_t docid) {
  if (exact != nullptr) return countExact(docid);
  if (mapping == nullptr) {
    if (!cursor || !cursor->seek(docid)) return 0;
    return distinctValues(cursor->begin(), cursor->end());
  }
  if (!distinct()) {
    auto [first, end] = mapping->range(docid);
    return end - first;
  }
  auto family = mapping->owners.seek(docid);
  int64_t total = 0;
  for (int32_t row = family.first; row < family.end; row++) {
    if (mapping->values.seek(row)) total += distinctValues(mapping->values.begin(), mapping->values.end());
  }
  return total;
}

int64_t BoundValueCounts::countDistinctShape(DocSet* domain, int32_t maxDoc) {
  if (domain != nullptr) return countDocs(domain, maxDoc);
  int64_t total = 0;
  shape->forEachDoc([&](int32_t, int64_t first, int64_t end) LUXIR_INLINE {
    total += end - first > 1 ? distinctValues(first, end) : end - first;
  });
  return total;
}

int64_t BoundValueCounts::countDocs(DocSet* domain, int32_t maxDoc) {
  int64_t total = 0;
  forEachDomainDoc(domain, maxDoc, [&](int32_t doc) { total += count(doc); });
  return total;
}

int64_t BoundValueCounts::countNonNaN(DocSet* domain, int32_t maxDoc) {
  IntColReader& column = *exact->nodes[node].column;
  int64_t largest = largestNumber(exact->program.nodes[node].columnType);
  if (domain == nullptr) {
    // Only blocks whose zone reaches above +Inf hold NaN.
    int64_t total = column.numValues();
    std::array<int64_t, NumColumnFormat::BULK_SIZE> frame;
    for (int64_t block = 0; block < column.numBlocks(); block++) {
      if (column.blockZone(block).max <= largest) continue;
      int64_t rank = block * IntColReader::BLOCK_SIZE;
      int64_t end = rank + column.valuesInBlock(block);
      while (rank < end) {
        uint32_t count = 0;
        int64_t start = column.decodeValueSubBlock(rank, frame.data(), count);
        for (uint32_t i = 0; i < count; i++) total -= frame[i] > largest;
        rank = start + count;
      }
    }
    return total;
  }
  int64_t total = 0;
  int64_t missing = 0;
  forEachIntColValue(domain, column, maxDoc, missing, [&](int32_t docid, int64_t raw) LUXIR_INLINE {
    unused(docid);
    total += raw <= largest;
  });
  return total;
}

int64_t BoundValueCounts::countShape(DocSet* domain, int32_t maxDoc) {
  if (domain == nullptr) return shape->numValues();
  const DocsReader& docs = shape->docsReader();
  if (docs.noRows()) return 0;
  int64_t card = domain->card();
  const FixedBitSet* bits = domain->type == DocSet::Type::BITSET ? &((BitDocSet*)domain)->bits() : nullptr;
  if (!shape->multiValued()) {
    // One value per document holding the field.
    if (docs.allRows()) return card;
    if (bits != nullptr) return docs.bitset()->intersectionCardinality(*bits);
    DomainView view(domain, maxDoc);
    return card - countMissingInDomain(view, docs);
  }
  int64_t withField = docs.docsWithField();
  if (bits == nullptr || card * SEEK_RATIO <= withField) return countDocs(domain, maxDoc);
  if ((maxDoc - card) * SEEK_RATIO <= withField) {
    // Most documents are in the domain (deletes): subtract the others.
    assert(bits->size() >= maxDoc);
    int64_t total = shape->numValues();
    size_t numWords = FixedBitSet::sizeInWords(maxDoc);
    for (size_t word = 0; word < numWords; word++) {
      uint64_t outside = ~bits->words[word];
      if (word + 1 == numWords && maxDoc % 64 != 0) outside &= (uint64_t{1} << (maxDoc % 64)) - 1;
      for (; outside != 0; outside &= outside - 1) {
        int32_t doc = (int32_t)(word * 64) + std::countr_zero(outside);
        if (cursor->seek(doc)) total -= cursor->count();
      }
    }
    return total;
  }
  int64_t total = 0;
  shape->forEachDoc([&](int32_t doc, int64_t first, int64_t end) LUXIR_INLINE {
    total += bits->get(doc) ? end - first : 0;
  });
  return total;
}

int64_t BoundValueCounts::countDomain(DocSet* domain, int32_t maxDoc) {
  if (exact != nullptr) {
    return mapping == nullptr ? countNonNaN(domain, maxDoc) : countDocs(domain, maxDoc);
  }
  if (mapping != nullptr) return countDocs(domain, maxDoc);
  if (shape == nullptr) return 0;
  if (distinct()) return countDistinctShape(domain, maxDoc);
  return countShape(domain, maxDoc);
}

BoundValueCounts* bindValueCounts(MemPool& pool, const ValueProgram& input, BoundValueProgram& values,
                                  IndexReader::Segment& segment, ValueFieldInfos fields,
                                  bool distinctTerms, bool terms) {
  const ValueNode& root = input.root();
  BoundValueNode& rootBinding = values.nodes[input.rootNode];
  auto* counts = pool.make<BoundValueCounts>();
  auto& source = root.source ? root.source->segments()[(size_t)segment.ord] : segment;
  // A nested column without a mapping is absent from the segment.
  const DecodedFieldRecord* info = nullptr;
  if (rootBinding.mapping != nullptr || !root.source) {
    info = fields[input.rootNode].at(source);
    if (info != nullptr && !info->hasColumn()) info = nullptr;
  }
  if (info == nullptr) return counts;
  if (rootBinding.mapping != nullptr) {
    counts->mapping = rootBinding.mapping;
  } else {
    counts->shape = rootBinding.stringColumn != nullptr ? &rootBinding.stringColumn->shape
        : pool.make<ColumnShape>(segment.postingsReader(), *info);
    counts->cursor.emplace(*counts->shape);
  }
  // Repeats within an ARRAY terms column count once.
  if (distinctTerms && terms && (info->flags & FieldType::MULTI_ARRAY) != 0 && info->endValueRanks()) {
    if (info->ordColumn() != nullptr) {
      counts->ords = pool.make<OrdColReader::BulkOrds>(
          *pool.make<OrdColReader>(source.postingsReader(), *info));
    } else {
      counts->strings = pool.make<StrColReader::DocValues>(
          *pool.make<StrColReader>(source.postingsReader(), *info));
    }
  }
  if (root.columnType == FieldType::FLOAT || root.columnType == FieldType::DOUBLE) {
    const auto* bounds = info->scalarBounds();
    if (rootBinding.column && (bounds == nullptr || bounds->max > largestNumber(root.columnType))) {
      counts->exact = &values;
      counts->node = input.rootNode;
    }
  }
  return counts;
}

} // namespace luxir
