// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/search/PostingsIntersection.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/OrdMap.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/luxir_util.h"
#include <optional>
#include <boost/unordered/unordered_flat_set.hpp>
#include "FacetCountResource.h"

namespace luxir {

// How the domain will be walked, for the piece's human-readable detail.
// ARRAY domains point-select ords. Bitset domains adapt for DOCID columns and
// retain fixed bulk decoding for RANK columns; null domains use fixed bulk.
inline const char* domainDesc(DocSet* domain, bool docIdIndexed) {
  if (domain == nullptr) {
    return "all-docs domain, bulk ord loads";
  }
  if (domain->type == DocSet::Type::ARRAY) {
    return "array domain, point ord loads";
  }
  return docIdIndexed ? "bitset domain, adaptive point/bulk ord loads"
                      : "bitset domain, bulk ord loads";
}

inline const char* domainDesc(DocSet* domain) {
  return domain == nullptr ? "all-docs domain"
      : domain->type == DocSet::Type::ARRAY ? "array domain, point ord loads"
                                            : "bitset domain";
}

// Resolved once per (segment, facet), rather than rediscovering the domain
// representation for every term.
struct DomainView {
  DocSet* domain;
  const FixedBitSet* bits;
  ArrDocSet* arr;
  int32_t maxDoc;
  int32_t card;
  int32_t compCard;
  std::optional<FixedBitSet> ownedBits;

  DomainView(DocSet* domain, int32_t maxDoc)
      : domain(domain),
        bits(domain != nullptr && domain->type == DocSet::Type::BITSET
                 ? &((BitDocSet*)domain)->bits()
                 : nullptr),
        arr(domain != nullptr && domain->type == DocSet::Type::ARRAY
                ? (ArrDocSet*)domain
                : nullptr),
        maxDoc(maxDoc),
        card(domain != nullptr ? domain->card() : maxDoc),
        compCard(maxDoc - card) {
    assert(card >= 0 && card <= maxDoc);
  }

  // Expand an array domain into a pool-backed bitset so per-term counting can
  // probe O(1) and AND whole word blocks. One expansion per (segment, facet)
  // amortized over every counted term; `arr` stays set for the paths where the
  // sorted array is the better representation.
  void materializeBits(MemPool& pool) {
    if (bits != nullptr || arr == nullptr) {
      return;
    }
    size_t numWords = FixedBitSet::sizeInWords(maxDoc);
    auto* words = (uint64_t*) pool.alloc(numWords * sizeof(uint64_t),
                                         alignof(uint64_t));
    memset(words, 0, numWords * sizeof(uint64_t));
    for (int32_t doc : arr->docs()) {
      words[(uint32_t) doc >> 6] |= 1ULL << (doc & 63);
    }
    ownedBits.emplace(words, maxDoc);
    bits = &*ownedBits;
  }
};

// Run body(begin, end) over [0, n) in request-poll chunks, so a tight
// per-document loop keeps its shape between checkpoints.
template <class Body>
LUXIR_INLINE inline void forEachDocChunk(int32_t n, Body&& body) {
  for (int32_t begin = 0; begin < n;) {
    pollReadWindow();
    int32_t end = n - begin > (int32_t)READ_POLL_DOCS ? begin + (int32_t)READ_POLL_DOCS : n;
    body(begin, end);
    begin = end;
  }
}

// Walk every document in a null (all docs), array, or bitset domain. The
// bitset arm mirrors the established column-domain loop: never ask
// nextSetBit() to start at maxDoc when the last document is set.
template <class F>
void forEachDomainDoc(DocSet* domain, int32_t maxDoc, F&& callback) {
  if (domain == nullptr) {
    forEachDocChunk(maxDoc, [&](int32_t begin, int32_t end) {
      for (int32_t doc = begin; doc < end; doc++) callback(doc);
    });
    return;
  }
  if (domain->type == DocSet::Type::ARRAY) {
    std::span<int32_t> docs = ((ArrDocSet*)domain)->docs();
    forEachDocChunk((int32_t)docs.size(), [&](int32_t begin, int32_t end) {
      for (int32_t i = begin; i < end; i++) callback(docs[(size_t)i]);
    });
    return;
  }

  const FixedBitSet& bits = ((BitDocSet*)domain)->bits();
  ReadRequestPoll poll(READ_POLL_DOCS);
  int32_t doc = -1;
  while (doc + 1 < maxDoc) {
    doc = bits.nextSetBit(doc + 1);
    if (doc >= maxDoc) break;
    poll();
    callback(doc);
  }
}

// Count one term's postings in the domain. Counting callers materialize an
// array domain's bitset once per (segment, facet), so the common route for
// every domain shape is one block-wise walk of the postings: word and
// contiguous blocks count by AND+popcount straight from the stream, packed
// blocks decode and probe O(1) bits.
//
// The exception is a very sparse domain against a much longer postings list,
// where driving the domain and advancing the postings through the skip
// structure leaps whole undecoded blocks. That needs the domain's doc spacing
// to exceed a block's doc span, i.e. docFreq > card * DOCS_BLOCK_SIZE - only
// reachable by array domains (a bitset domain's card is at least
// maxDoc / 32, putting the crossover past maxDoc).
inline int32_t countTermInDomain(const DomainView& view, DocsOnlyEnum& postings,
                                 int32_t docFreq) {
  pollReadWindow();
  // RootOp only uses a null domain when the segment has no deletions. Thus an
  // empty complement means the domain is all [0,maxDoc), and deletion-unaware
  // docFreq is already the exact answer without advancing postings.
  if (view.compCard == 0) {
    return docFreq;
  }
  assert(view.domain != nullptr);  // a null domain always has an empty complement
  if (view.card == 0) {
    return 0;
  }

  if (view.arr != nullptr
      && shouldDrivePostingsFromArray(docFreq, view.card)) {
    // Domain drive: advance postings to each array doc, galloping the array
    // cursor to wherever the postings actually land.
    int32_t hits = 0;
    std::span<int32_t> docs = view.arr->docs();
    const int32_t* p = docs.data();
    const int32_t* end = p + docs.size();
    while (p != end) {
      int32_t target = *p;
      if (postings.docId() < target
          && postings.advance(target) == DocsEnumMeta::END) {
        break;
      }
      int32_t landing = postings.docId();
      if (landing == target) {
        hits++;
        p++;
      } else {
        assert(landing > target);
        p = screaming::gallopLowerBound(p + 1, end, landing);
      }
    }
    return hits;
  }

  assert(view.bits != nullptr);  // counting callers materialize array domains
  return postings.countInBitSet(
      {view.bits->words, FixedBitSet::sizeInWords(view.bits->size())});
}

// Number of in-domain docs without the field. DocsReader's bitset is the
// segment-wide docs-with-field set, so this is shared by text facets and the
// term-driven string strategy. Drives from the smaller side: either the domain
// walks and the field set advances underneath it, or the field set walks and
// the resolved domain representation answers O(1) probes.
inline int32_t countMissingInDomain(const DomainView& view,
                                    const DocsReader& docsReader) {
  if (docsReader.noRows()) return view.card;
  if (docsReader.allRows()) return 0;
  if (view.domain == nullptr) {
    return view.card - docsReader.docsWithField();
  }

  const auto& bits = *docsReader.bitset();
  int32_t haveField = 0;
  if (view.card <= docsReader.docsWithField()) {
    screaming::BitSet::Iterator it(bits);
    if (view.arr != nullptr) {
      for (int32_t doc : view.arr->docs()) {
        if (it.val() < doc && it.advance(doc) == screaming::BitSet::END) {
          break;
        }
        haveField += (int32_t) (it.val() == doc);
      }
    } else {
      int32_t doc = 0;
      while (doc < view.maxDoc) {
        doc = view.bits->nextSetBit(doc);
        if (doc >= view.maxDoc) {
          break;
        }
        if (it.val() < doc && it.advance(doc) == screaming::BitSet::END) {
          break;
        }
        haveField += (int32_t) (it.val() == doc);
        doc = std::max(doc + 1, it.val());
      }
    }
  } else {
    screaming::BitSet::Iterator it(bits);
    if (view.bits != nullptr) {
      for (int32_t doc = it.next(); doc != screaming::BitSet::END;
           doc = it.next()) {
        haveField += (int32_t) view.bits->get(doc);
      }
    } else {
      std::span<int32_t> docs = view.arr->docs();
      const int32_t* lo = docs.data();
      const int32_t* hi = lo + docs.size();
      for (int32_t doc = it.next(); doc != screaming::BitSet::END;
           doc = it.next()) {
        lo = screaming::gallopLowerBound(lo, hi, doc);
        if (lo == hi) {
          break;
        }
        haveField += (int32_t) (*lo == doc);
      }
    }
  }
  assert(haveField <= view.card);
  return view.card - haveField;
}

// A sparse (array) domain decodes values by point, big-skipping the column
// with SparseIterator; bitset and all-docs domains use the block-decoding
// BulkIterator. Every walk over an int column follows this one rule.
inline bool sparseIntColWalk(const DocSet* domain) {
  return domain != nullptr && domain->type == DocSet::Type::ARRAY;
}

// Call visit.template operator()<Iterator>() with the walk's iterator type.
template <typename Visit>
void withIntColIteratorType(const DocSet* domain, Visit&& visit) {
  if (sparseIntColWalk(domain)) visit.template operator()<IntColReader::SparseIterator>();
  else visit.template operator()<IntColReader::Iterator>();
}

// Walk an int column for callers that need the doc for each value. Values-only
// callers can use forEachIntColBatch to consume a batch at a time.
//
// callback(int32_t docid, int64_t value) is invoked once per value of each
// in-domain doc that has the field.  In-domain docs with no value bump
// missing_num.  The field-absent case is the caller's responsibility (it must
// be handled before constructing intColReader).
//
// IMPORTANT: mark the callback LUXIR_INLINE at the call site (e.g.
// `[&](int32_t docid, int64_t val) LUXIR_INLINE { ... }`).  The per-value work
// is the hot loop body; always_inline folds it into the loop here instead of
// leaving it to the inliner's heuristics through this template layer.
template <class F>
void forEachIntColValue(DocSet* domain, IntColReader& intColReader,
                        int32_t maxDoc, int64_t& missing_num, F&& callback) {
  if (sparseIntColWalk(domain)) {
    // Sparse domain: iterate the (sorted) doc list and big-skip the column with
    // the value-decoding SparseIterator.
    ArrDocSet* arrDocs = (ArrDocSet*) domain;
    IntColReader::SparseIterator iter(intColReader);
    ReadRequestPoll poll(READ_POLL_DOCS);
    if (!intColReader.multiValued()) {
      for (auto docid : arrDocs->docs()) {
        poll();
        if (iter.docId() < docid) {
          iter.advance(docid);
        }
        if (iter.docId() == docid) {
          callback(docid, iter.value<false>());
        } else {
          missing_num++;
        }
      }
    } else {
      for (auto docid : arrDocs->docs()) {
        poll();
        if (iter.docId() < docid) {
          iter.advance(docid);
        }
        if (iter.docId() == docid) {
          auto [start, end] = intColReader.getStartEndValueRank(iter.rank());
          for (int64_t vrank = start; vrank < end; vrank++) {
            callback(docid, iter.values().valueAt(vrank));
          }
        } else {
          missing_num++;
        }
      }
    }
    return;
  }

  // Bitset domain or null domain (every doc): dense scan with the
  // block-decoding BulkIterator. One loop per domain and value shape, so each
  // loop carries only its own shape's per-document work. A bitset domain is
  // drained a word at a time; nextSetBit only finds the next nonempty word.
  const FixedBitSet* bits = nullptr;
  if (domain) {
    bits = &((BitDocSet*) domain)->bits();
  }
  auto scan = [&]<bool Bits, bool Multi>() LUXIR_INLINE {
    IntColReader::Iterator intColIter(intColReader);
    auto visit = [&](int32_t docid) LUXIR_INLINE {
      if (intColIter.docId() < docid) {
        intColIter.advance(docid);
      }
      if (intColIter.docId() != docid) {
        missing_num++;
      } else if constexpr (!Multi) {
        callback(docid, intColIter.value<false>());
      } else {
        auto [start, end] = intColReader.getStartEndValueRank(intColIter.rank());
        auto n = end - start;
        for (int64_t vrank = 0; vrank < n; vrank++) {
          callback(docid, intColIter.values().valueAt(start + vrank));
        }
      }
    };
    if constexpr (Bits) {
      ReadRequestPoll poll(READ_POLL_DOCS / 64);
      int32_t docid = bits->nextSetBit(0, maxDoc);
      while (docid < maxDoc) {
        poll();
        int32_t base = docid & ~63;
        uint64_t word = bits->words[(uint32_t) docid >> 6] & (~0ULL << (docid & 63));
        if (maxDoc - base < 64) {
          word &= (1ULL << (maxDoc - base)) - 1;
        }
        do {
          visit(base + std::countr_zero(word));
          word &= word - 1;
        } while (word != 0);
        docid = bits->nextSetBit(base + 64, maxDoc);
      }
    } else {
      forEachDocChunk(maxDoc, [&](int32_t begin, int32_t end) LUXIR_INLINE {
        for (int32_t docid = begin; docid < end; docid++) visit(docid);
      });
    }
  };
  bool multi = intColReader.multiValued();
  if (bits) {
    multi ? scan.template operator()<true, true>() : scan.template operator()<true, false>();
  } else {
    multi ? scan.template operator()<false, true>() : scan.template operator()<false, false>();
  }
}

// What a zone-pruned int column walk does with one zone (a block, or one of
// its leaves).
enum class IntZoneVerdict : uint8_t {
  SKIP,    // no value of the zone contributes
  WHOLE,   // every value contributes alike: one visitor.run(), no decode
  VALUES   // decode: a block retries leaf by leaf, a leaf calls visitor.value()
};

// The in-domain values of one WHOLE zone. [begin, end) are value ranks; a walk
// with a domain, or for a visitor that needsDocs(), is over a leafBounded()
// column, where they are also the docs.
struct IntZoneRun {
  enum class Kind : uint8_t { ALL, BITS, ARRAY };
  int64_t begin;
  int64_t end;
  int64_t count;  // in-domain values, > 0
  Kind kind;
  const uint64_t* words;          // BITS: the domain words from doc begin
  std::span<const int32_t> docs;  // ARRAY: the domain docs in [begin, end)
};

// A zone walk reads a run-shaped block's runs under an array domain with at
// least one doc per this many ranks; sparser ones point-read.
constexpr int64_t INT_COL_ARRAY_RUN_DOCS = 16;
// It counts a DICT block's codes where a leaf has at least this many values
// per dictionary entry, so each valueCount stands for several values.
constexpr uint64_t INT_COL_CODE_REPEATS = 8;

// The in-domain values of ranks [from, to) of a zone walk (walkIntColZones),
// as an IntZoneRun: their count, and for a needsDocs() visitor over a bitset
// domain the domain words from rank `from` (copied into `shifted` when `from`
// is not word-aligned). `docs` advances past an array domain's docs in it.
template <class V>
LUXIR_INLINE inline IntZoneRun intColDomainRun(int64_t from, int64_t to, IntZoneRun::Kind kind,
                                        const uint64_t* words, const int32_t*& docs,
                                        const int32_t* docsEnd, uint64_t* shifted) {
  using Kind = IntZoneRun::Kind;
  IntZoneRun run{from, to, 0, kind, nullptr, {}};
  auto wordAt = [&](int64_t w) {
    uint64_t word = words[w];
    int64_t validBits = to - w * 64;
    if (validBits < 64) word &= (1ULL << validBits) - 1;
    return word;
  };
  if (kind == Kind::ALL) {
    run.count = to - from;
  } else if (kind == Kind::BITS) {
    int64_t first = from / 64;
    int64_t last = (to - 1) / 64;
    for (int64_t w = first; w <= last; w++) {
      uint64_t word = wordAt(w);
      if (w == first) word &= ~0ULL << (from % 64);
      run.count += std::popcount(word);
    }
    if (V::needsDocs() && run.count > 0) {
      if (from % 64 == 0) {
        run.words = words + first;
      } else {
        int shift = (int)(from % 64);
        for (int64_t w = first, i = 0; w <= last; w++, i++) {
          uint64_t high = w + 1 <= last ? words[w + 1] : 0;
          shifted[i] = (words[w] >> shift) | (high << (64 - shift));
        }
        run.words = shifted;
      }
    }
  } else {
    const int32_t* stop = screaming::gallopLowerBound(docs, docsEnd, (int32_t)to);
    run.docs = {docs, stop};
    run.count = (int64_t)run.docs.size();
    docs = stop;
  }
  return run;
}

// A run-shaped block's ranks [begin, end) of a zone walk, run by run
// (walkIntColZones): `docs` to `docsEnd` are an array domain's docs there.
// Out of line, so the frame walk that carries the other blocks keeps its
// state in registers.
template <class V>
LUXIR_NOINLINE void walkIntColRuns(const NumColumn& values, int64_t begin, int64_t end,
                                   IntZoneRun::Kind kind, const uint64_t* words,
                                   const int32_t* docs, const int32_t* docsEnd, V& visitor) {
  using Kind = IntZoneRun::Kind;
  uint64_t shifted[NumColumnFormat::BLOCK_SIZE / 64 + 1];
  values.forEachRun(begin, end, [&](int64_t from, int64_t to, int64_t value) {
    IntZoneRun run = intColDomainRun<V>(from, to, kind, words, docs, docsEnd, shifted);
    if (run.count == 0) return;
    if constexpr (requires { visitor.valueRun(run, value); }) {
      visitor.valueRun(run, value);
    } else {
      switch (visitor.zone(value, value)) {
      case IntZoneVerdict::SKIP:
        return;
      case IntZoneVerdict::WHOLE:
        visitor.run(run);
        return;
      case IntZoneVerdict::VALUES:
        if (kind == Kind::ALL) {
          for (int64_t rank = from; rank < to; rank++) visitor.value(rank, value);
        } else if (kind == Kind::ARRAY) {
          for (int32_t doc : run.docs) visitor.value((int64_t)doc, value);
        } else {
          for (int64_t w = from / 64; w * 64 < to; w++) {
            uint64_t word = words[w];
            if (to - w * 64 < 64) word &= (1ULL << (to - w * 64)) - 1;
            if (w == from / 64) word &= ~0ULL << (from % 64);
            for (; word != 0; word &= word - 1) {
              visitor.value(w * 64 + std::countr_zero(word), value);
            }
          }
        }
        return;
      }
    }
  });
}

// A DICT block's ranks [begin, end) of a zone walk with no array domain:
// the dictionary codes of the in-domain values, counted, then handed to
// visitor.valueCount once per code present, in code (value) order.
template <class V>
LUXIR_NOINLINE void countIntColCodes(const NumColumn& values, int64_t begin, int64_t end,
                                     IntZoneRun::Kind kind, const uint64_t* words,
                                     V& visitor) {
  constexpr int64_t FRAME = NumColumnFormat::BULK_SIZE;
  uint32_t counts[NumColumnFormat::MAX_DICT_SIZE];
  auto dict = values.dictionary(begin / NumColumnFormat::BLOCK_SIZE);
  std::fill_n(counts, dict.size(), 0u);
  uint32_t codes[FRAME];
  auto wordAt = [&](int64_t w) {
    uint64_t word = words[w];
    if (end - w * 64 < 64) word &= (1ULL << (end - w * 64)) - 1;
    return word;
  };
  for (int64_t start = begin; start < end; start += FRAME) {
    uint64_t lowWord = ~0ULL;
    uint64_t highWord = ~0ULL;
    if (kind == IntZoneRun::Kind::BITS) {
      lowWord = wordAt(start / 64);
      highWord = start + 64 < end ? wordAt(start / 64 + 1) : 0;
      if ((lowWord | highWord) == 0) continue;
    }
    uint32_t count;
    [[maybe_unused]] int64_t decoded = values.decodeResidualFrame(start, codes, count);
    assert(decoded == start);
    if (kind == IntZoneRun::Kind::ALL
        || std::popcount(lowWord) + std::popcount(highWord) == (int)count) {
      for (uint32_t i = 0; i < count; i++) counts[codes[i]]++;
      continue;
    }
    for (; lowWord != 0; lowWord &= lowWord - 1) counts[codes[std::countr_zero(lowWord)]]++;
    for (; highWord != 0; highWord &= highWord - 1) {
      counts[codes[64 + std::countr_zero(highWord)]]++;
    }
  }
  for (uint32_t code = 0; code < dict.size(); code++) {
    if (counts[code] != 0) visitor.valueCount(dict[code], (int64_t)counts[code]);
  }
}

// Whether block `info` packs its values, two at most, at one bit each: a
// packed word holds 64 of them, a set bit for the greater.
inline bool intColBlockOneBit(const NumBlockInfo& info) {
  return info.residualComparable() && info.bits() == 1;
}

// The in-domain values among ranks [begin, end) of a one-bit block
// (intColBlockOneBit), begin a multiple of 64: how many are the block's
// lesser value and how many its greater. No array domain.
LUXIR_NOINLINE inline std::pair<int64_t, int64_t> countIntColBits(
    const NumColumn& values, int64_t begin, int64_t end, IntZoneRun::Kind kind,
    const uint64_t* words) {
  assert(begin % 64 == 0 && kind != IntZoneRun::Kind::ARRAY);
  int64_t block = begin / NumColumnFormat::BLOCK_SIZE;
  const char* packed = values.blockPayload(block)
      + (begin - block * NumColumnFormat::BLOCK_SIZE) / 8;
  int64_t total = 0;
  int64_t greater = 0;
  for (int64_t rank = begin; rank < end; rank += 64, packed += 8) {
    uint64_t in = kind == IntZoneRun::Kind::BITS ? words[rank / 64] : ~0ULL;
    if (end - rank < 64) in &= (1ULL << (end - rank)) - 1;
    total += std::popcount(in);
    // The last load can pass the packed values, within LinearPack::TAIL_PAD.
    greater += std::popcount(in & loadUnaligned<uint64_t>(packed));
  }
  return {total - greater, greater};
}

// Whether a zone walk (walkIntColZones) reads block `info` by its structure
// rather than frame by frame: a constant or RUNS block, or, for a visitor
// with valueCount, a one-bit block or a DICT block small enough to count.
template <class V>
bool intColBlockStructured(const NumBlockInfo& info) {
  if (info.runShaped()) return true;
  if constexpr (requires(V& v) { v.valueCount(int64_t(), int64_t()); }) {
    if (V::needsDocs()) return false;
    if (intColBlockOneBit(info)) return true;
    // Codes of at most 8 bits index the count table whatever they hold.
    return info.kind() == NumBlockKind::DICT && info.bits() <= 8
        && info.dictSize() * INT_COL_CODE_REPEATS <= NumColumnFormat::LEAF_ZONE_SIZE;
  }
  return false;
}

// Walks ranks [begin, end) of a structured block (intColBlockStructured) by
// its structure, out of line so the frame walk that carries the other
// blocks keeps its shape: a run-shaped block run by run, a one-bit block by
// its packed words and a DICT block by code counts (no array domain for
// either; walkIntColZones point-reads those).
template <class V>
LUXIR_NOINLINE void walkIntColStructure(const NumColumn& values, int64_t begin, int64_t end,
                                        IntZoneRun::Kind kind, const uint64_t* words,
                                        const int32_t* docs, const int32_t* docsEnd,
                                        V& visitor) {
  const NumBlockInfo& info = values.blockInfo(begin / NumColumnFormat::BLOCK_SIZE);
  if (info.runShaped()) {
    walkIntColRuns(values, begin, end, kind, words, docs, docsEnd, visitor);
    return;
  }
  if constexpr (requires { visitor.valueCount(begin, end); }) {
    assert(kind != IntZoneRun::Kind::ARRAY);
    if (intColBlockOneBit(info)) {
      auto [lesser, greater] = countIntColBits(values, begin, end, kind, words);
      if (lesser != 0) visitor.valueCount((int64_t)info.baseBits, lesser);
      if (greater != 0) visitor.valueCount((int64_t)(info.baseBits + info.gcd), greater);
      return;
    }
    countIntColCodes(values, begin, end, kind, words, visitor);
  } else {
    assert(false);
  }
}

// Visit a rank domain through the column index. openValues() supplies the
// payload on demand. A visitor may fold a fully covered leaf from metadata;
// returning false from coveredLeaf falls through to the ordinary frame walk.
//
// A zone that needs its values is walked by the block's structure where it
// has one, never decoding a frame:
//   - a run-shaped block (NumColumn::forEachRun: a RUNS block, or a constant
//     one) goes run by run. Each run of equal values with in-domain values
//     reaches visitor.valueRun(IntZoneRun, value) when the visitor defines
//     it; otherwise zone(value, value) classifies the run, and a WHOLE run
//     reaches run() and a VALUES one value() per in-domain value.
//   - a DICT block whose dictionary is small next to the zone, for a
//     visitor that defines valueCount(value, count) and needs no docs,
//     counts its dictionary codes over the zone's in-domain values and calls
//     valueCount once per code present, in code (value) order.
//   - a one-bit block, for such a visitor, counts its two values from its
//     packed words, 64 at a time.
// Either way a zone's runs and counts follow its zone() call, as its values
// otherwise would. Under an array domain, blocks and leaves holding none of
// its docs are skipped without a zone() call, and the docs of a DICT or
// RUNS block too sparse for its runs point-read through a reader opened
// once per block (NumBlockPointReader).
template <class Open, class V>
void walkIntColZones(DocSet* domain, const NumColumnFormat::LeafMeta& leaves,
                     Open&& openValues, V& visitor) {
  constexpr int64_t BLOCK = NumColumnFormat::BLOCK_SIZE;
  constexpr int64_t LEAF = NumColumnFormat::LEAF_ZONE_SIZE;
  constexpr int64_t FRAME = NumColumnFormat::BULK_SIZE;

  using Kind = IntZoneRun::Kind;
  Kind kind = domain == nullptr ? Kind::ALL
      : domain->type == DocSet::Type::ARRAY ? Kind::ARRAY : Kind::BITS;
  const uint64_t* words = kind == Kind::BITS
      ? ((BitDocSet*)domain)->bits().words : nullptr;
  const int32_t* arrNext = nullptr;
  const int32_t* arrEnd = nullptr;
  if (kind == Kind::ARRAY) {
    std::span<int32_t> docs = ((ArrDocSet*)domain)->docs();
    arrNext = docs.data();
    arrEnd = arrNext + docs.size();
  }
  // What the walk reads of block classifiedBlock's descriptor in the index,
  // taken on its first zone that needs values: whether it has a structure
  // the walk reads (intColBlockStructured), whether that structure is runs,
  // and whether array-domain point reads go through pointReader (a DICT or
  // RUNS block). pointBlock is the block pointReader holds, -2 - b after
  // block b turned out to be one it cannot read, -1 before any.
  int64_t classifiedBlock = -1;
  bool structured = false;
  bool structuredRuns = false;
  bool codecBlock = false;
  int64_t pointBlock = -1;
  NumBlockPointReader pointReader;
  auto classify = [&](int64_t block) {
    const NumBlockInfo& info = leaves.blockInfo(block);
    classifiedBlock = block;
    structured = intColBlockStructured<V>(info);
    structuredRuns = info.runShaped();
    codecBlock = kind == Kind::ARRAY
        && (info.kind() == NumBlockKind::DICT || info.kind() == NumBlockKind::RUNS);
  };
  // Domain word `word` of a zone ending at `end`, masked there.
  auto wordAt = [&](int64_t word, int64_t end) LUXIR_INLINE {
    uint64_t w = words[word];
    int64_t validBits = end - word * 64;
    if (validBits < 64) w &= (1ULL << validBits) - 1;
    return w;
  };
  int64_t frame[FRAME];
  // The payload, opened on the first zone that needs it.
  const NumColumn* opened = nullptr;
  auto values = [&]() LUXIR_INLINE -> const NumColumn& {
    if (opened == nullptr) opened = &openValues();
    return *opened;
  };

  auto visitZone = [&](int64_t begin, int64_t end, IntZoneVerdict verdict, bool leaf) {
    const int32_t* arrBegin = arrNext;
    if (kind == Kind::ARRAY) {
      arrNext = screaming::gallopLowerBound(arrNext, arrEnd, (int32_t)end);
    }
    if (verdict == IntZoneVerdict::SKIP) return;
    if (verdict == IntZoneVerdict::WHOLE) {
      IntZoneRun run{begin, end, 0, kind, nullptr, {}};
      if (kind == Kind::ALL) {
        run.count = end - begin;
      } else if (kind == Kind::BITS) {
        run.words = words + begin / 64;
        for (int64_t w = begin / 64; w * 64 < end; w++) {
          run.count += std::popcount(wordAt(w, end));
        }
      } else {
        run.docs = {arrBegin, arrNext};
        run.count = (int64_t)run.docs.size();
      }
      if (run.count > 0) visitor.run(run);
      return;
    }
    if constexpr (requires { visitor.coveredLeaf(begin, end); }) {
      if (leaf) {
        bool covered = kind != Kind::ARRAY || arrNext - arrBegin == end - begin;
        if (kind == Kind::BITS) {
          for (int64_t w = begin / 64; w * 64 < end; w++) {
            uint64_t mask = ~uint64_t{0} >> std::max<int64_t>(0, (w + 1) * 64 - end);
            if ((words[w] & mask) != mask) {
              covered = false;
              break;
            }
          }
        }
        if (covered && visitor.coveredLeaf(begin, end)) return;
      }
    }
    // A zone with no domain doc reads nothing, not even its descriptor.
    if (kind == Kind::ARRAY && arrBegin == arrNext) return;
    if (kind == Kind::BITS) {
      uint64_t any = 0;
      for (int64_t w = begin / 64; w * 64 < end; w++) any |= wordAt(w, end);
      if (any == 0) return;
    }
    const NumColumn& column = values();
    if (classifiedBlock != begin / BLOCK) classify(begin / BLOCK);
    // A block with a structure (constant, RUNS, one-bit, a small DICT) is
    // walked by it, out of line, except under an array domain too sparse for
    // its runs (or a block without runs under any array domain): those docs
    // point-read below like any block's.
    if (structured) [[unlikely]] {
      if (kind != Kind::ARRAY
          || (structuredRuns && (arrNext - arrBegin) * INT_COL_ARRAY_RUN_DOCS >= end - begin)) {
        walkIntColStructure(column, begin, end, kind, words, arrBegin, arrNext, visitor);
        return;
      }
    }
    if (kind == Kind::ARRAY) {
      if (codecBlock) [[unlikely]] {
        int64_t block = begin / BLOCK;
        if (pointBlock != block && pointBlock != -2 - block) {
          pointBlock = pointReader.open(column, block) ? block : -2 - block;
        }
        if (pointBlock == block) {
          int64_t blockStart = block * BLOCK;
          for (const int32_t* p = arrBegin; p != arrNext; p++) {
            visitor.value((int64_t)*p, pointReader.valueAt((uint32_t)(*p - blockStart)));
          }
          return;
        }
      }
      for (const int32_t* p = arrBegin; p != arrNext; p++) {
        visitor.value((int64_t)*p, column.valueAt(*p));
      }
      return;
    }
    for (int64_t start = begin; start < end; start += FRAME) {
      uint64_t lowWord = 0;
      uint64_t highWord = 0;
      if (kind == Kind::BITS) {
        lowWord = wordAt(start / 64, end);
        if (start + 64 < end) highWord = wordAt(start / 64 + 1, end);
        if ((lowWord | highWord) == 0) continue;
      }
      uint32_t count;
      [[maybe_unused]] int64_t decoded =
          column.decodeFrame(start, frame, count);
      assert(decoded == start);
      if constexpr (requires { visitor.frame(start, std::span<const int64_t>()); }) {
        // A frame wholly in the domain goes to the visitor at once.
        if (kind == Kind::ALL
            || std::popcount(lowWord) + std::popcount(highWord) == (int)count) {
          visitor.frame(start, std::span<const int64_t>(frame, count));
          continue;
        }
      }
      if (kind == Kind::ALL) {
        for (uint32_t i = 0; i < count; i++) visitor.value(start + i, frame[i]);
        continue;
      }
      for (; lowWord != 0; lowWord &= lowWord - 1) {
        int32_t i = std::countr_zero(lowWord);
        visitor.value(start + i, frame[i]);
      }
      for (; highWord != 0; highWord &= highWord - 1) {
        int32_t i = 64 + std::countr_zero(highWord);
        visitor.value(start + i, frame[i]);
      }
    }
  };

  int64_t numValues = leaves.numValues();
  for (int64_t block = 0; block < NumColumnFormat::blockCount(numValues); block++) {
    pollReadWindow();
    int64_t begin = block * BLOCK;
    int64_t end = std::min(begin + BLOCK, numValues);
    // An array domain with no doc in the block skips it unread.
    if (kind == Kind::ARRAY) {
      if (arrNext == arrEnd) break;
      if (*arrNext >= end) {
        block = *arrNext / BLOCK - 1;
        continue;
      }
    }
    NumBlockZone zone = leaves.blockZone(block);
    IntZoneVerdict verdict = visitor.zone(zone.min, zone.max);
    if (verdict != IntZoneVerdict::VALUES) {
      visitZone(begin, end, verdict, false);
      continue;
    }
    for (int64_t leafBegin = begin; leafBegin < end; leafBegin += LEAF) {
      int64_t leafEnd = std::min(leafBegin + LEAF, end);
      // A leaf with no doc of an array domain is skipped unclassified, as
      // a block with none is above: nothing in it reaches the visitor.
      if (kind == Kind::ARRAY && (arrNext == arrEnd || *arrNext >= leafEnd)) continue;
      NumBlockZone leaf = leaves.leafZone(leafBegin / LEAF);
      visitZone(leafBegin, leafEnd, visitor.zone(leaf.min, leaf.max), true);
    }
  }
}

// Walk an int column zone by zone: visitor.zone(min, max) classifies each
// block zone, and each leaf zone of a block it answers VALUES for. A WHOLE
// zone reaches visitor.run(IntZoneRun) with its in-domain count and no decode;
// a VALUES leaf decodes and calls visitor.value(rank, value) per in-domain
// value. In-domain docs without a value bump missing_num. A visitor that
// defines frame(start, std::span<const int64_t>) gets each decoded frame
// wholly in the domain through it, values from rank start, instead of one
// value() call per value.
//
// A domain needs value ranks to be docs, and so does a visitor that collects
// docs (V::needsDocs()), so either needs a leafBounded() column; otherwise this
// returns false having visited nothing and the caller walks docs
// (forEachIntColValue). Bitset domains decode a 128-value frame only when the
// frame has domain docs, array domains decode by point.
template <class V>
bool forEachIntColZone(DocSet* domain, const IntColReader& col, int32_t maxDoc,
                       int64_t& missing_num, V& visitor) {
  if ((domain != nullptr || V::needsDocs()) && !col.leafBounded()) return false;
  // A dense column has a value for every doc, so only a null domain (any
  // shape) can see docs without one.
  if (domain == nullptr) missing_num += maxDoc - col.docsWithField();

  walkIntColZones(domain, col.leafMeta(), [&]() -> const NumColumn& { return col.valueColumn(); }, visitor);
  return true;
}

template <class Consume>
struct IntColBatchVisitor {
  static constexpr size_t BATCH = 1024;
  int64_t* buffer;
  Consume& consume;
  size_t count = 0;

  static constexpr bool needsDocs() { return false; }
  // Every zone is walked: a constant one as a run (walkIntColRuns), the
  // rest by value. A fixed verdict keeps the walk's zone tests out of the
  // loop.
  IntZoneVerdict zone(int64_t, int64_t) { return IntZoneVerdict::VALUES; }
  void run(const IntZoneRun&) { assert(false); }
  void flush() {
    consume(std::span<const int64_t>(buffer, count));
    count = 0;
  }
  LUXIR_INLINE void value(int64_t, int64_t v) {
    buffer[count++] = v;
    if (count == BATCH) flush();
  }
  // A run's in-domain values are `count` copies of one value.
  void valueRun(const IntZoneRun& run, int64_t value) {
    for (int64_t left = run.count; left > 0;) {
      size_t n = std::min<size_t>((size_t)left, BATCH - count);
      std::fill_n(buffer + count, n, value);
      count += n;
      left -= (int64_t)n;
      if (count == BATCH) flush();
    }
  }
  LUXIR_INLINE void frame(int64_t, std::span<const int64_t> values) {
    while (!values.empty()) {
      size_t n = std::min(values.size(), BATCH - count);
      memcpy(buffer + count, values.data(), n * sizeof(int64_t));
      count += n;
      values = values.subspan(n);
      if (count == BATCH) flush();
    }
  }
};

// forEachIntColBatch with the caller's IntColBatchVisitor, which may also
// define coveredLeaf (walkIntColZones) for the zone walks.
template <class Visitor>
void forEachIntColBatches(DocSet* domain, IntColReader& col, int32_t maxDoc,
                          int64_t& missing_num, Visitor& visitor) {
  if (disableColumnBatchWalkForTests || sparseIntColWalk(domain) ||
      !forEachIntColZone(domain, col, maxDoc, missing_num, visitor)) {
    forEachIntColValue(domain, col, maxDoc, missing_num, [&](int32_t doc, int64_t value) LUXIR_INLINE {
      visitor.value(doc, value);
    });
  }
  if (visitor.count != 0) visitor.flush();
}

// Feed the in-domain values in doc order, in batches of 1024 followed by
// any partial batch. A null domain walks value ranks for any column shape.
// A bitset can select those ranks directly on a dense single-valued column.
// Other filtered domains walk docs. Both walks count docs without a value.
template <class Consume>
void forEachIntColBatch(DocSet* domain, IntColReader& col, int32_t maxDoc,
                        int64_t& missing_num, Consume&& consume) {
  int64_t buffer[IntColBatchVisitor<Consume>::BATCH];
  IntColBatchVisitor<Consume> visitor{buffer, consume};
  forEachIntColBatches(domain, col, maxDoc, missing_num, visitor);
}

// A domain's walk over an ord column, decoded BATCH_SIZE values at a time.
// The walk over the domain's shape and the column's format and indexing lives
// here, out of line and independent of what consumes the values: every
// caller shares this one copy of it and keeps only its own loop over a
// decoded batch. Values arrive in doc order with a document's values
// consecutive (a batch may end inside a multi-valued document); in-domain
// documents without a value are counted, not produced. Each batch's ords are
// mapped once, into the 0-based ord space the walk was asked for: a segment's
// SegToGlobal for global ords, or SegToGlobal::identity() for the segment's
// own term ords.
//
// Docid-indexed columns decode an array domain by point, a bitset domain
// (or its complement) per 128-doc block by point or one bulk unpack as
// OrdColReader::bulkBlock prices the block's hits, and a null domain in
// bulk. Rank-indexed columns decode an array domain by point and every
// other domain through bulk frames: domain density is in doc-id space and
// cannot price a value-rank decode.
class OrdValueBatches {
public:
  static constexpr int32_t BATCH_SIZE = 256;
  struct Batch {
    int32_t size = 0;
    int32_t docs[BATCH_SIZE];
    // As the column stores them: 1-based segment ords.
    int32_t stored[BATCH_SIZE];
    // In the walk's ord space.
    int64_t ords[BATCH_SIZE];
  };

  // complement walks the docs not in `domain`, which must then be a bitset.
  OrdValueBatches(DocSet* domain, const OrdColReader& column,
                  const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                  bool complement, OrdColReader::ForEachOrdStats* stats);

  // Refills `batch` with the walk's next values; false once none are left.
  LUXIR_NOINLINE bool next(Batch& batch);

  // Moves the walk forward so that later batches need not decode the docs
  // before `doc`; they may still start somewhat below it. missing() does not
  // count the documents passed over.
  void skipTo(int32_t doc);

  // In-domain documents without a value, so far.
  int64_t missing() const { return missingCount; }

private:
  enum class Walk : uint8_t { DOCID_ARRAY, DOCID_BITS, DOCID_ALL, RANK };
  // Where a rank walk takes its domain docs from.
  enum class Source : uint8_t { ARRAY, BITS, COMPLEMENT, ALL };

  const OrdColReader& column;
  OrdMap::SegToGlobal ordSpace;
  OrdColReader::ForEachOrdStats* stats;
  const FixedBitSet* bits = nullptr;
  const int32_t* arrayNext = nullptr;
  const int32_t* arrayEnd = nullptr;
  int32_t maxDoc;
  // The next doc (or block start) a bits or all-docs walk visits.
  int32_t cursor = 0;
  int32_t bulkMinHits = 0;
  uint64_t invertMask = 0;
  Walk walk;
  Source source = Source::ALL;
  int64_t missingCount = 0;
  // A rank walk's position in the docs with the field, and what remains of
  // a multi-valued document a full batch cut short.
  std::optional<OrdColReader::Iterator> rankIter;
  int32_t pendingDoc = -1;
  int64_t pendingRank = 0;
  int64_t pendingEnd = 0;

  void fillDocIdArray(Batch& batch);
  void fillDocIdBits(Batch& batch);
  void fillDocIdAll(Batch& batch);
  template <Source S> void fillRank(Batch& batch);
  template <Source S> int32_t nextRankDoc();
};

// A bucket-membership view of a lossless ord walk. ARRAY-only callers opt in;
// the SET batch decoder and its consumers retain their original loops.
class DistinctOrdValueBatches {
  OrdValueBatches& values;
  FacetCountResource resource;
  boost::unordered_flat_set<int64_t, boost::hash<int64_t>, std::equal_to<int64_t>,
      std::pmr::polymorphic_allocator<int64_t>> seen;
  int32_t lastDoc = -1;
public:
  DistinctOrdValueBatches(OrdValueBatches& values, RequestMemTracker& tracker, std::string_view label)
      : values(values), resource(tracker, label, "facet document dedup"), seen(&resource) {}
  bool next(OrdValueBatches::Batch& batch);
};

template <class F>
void LUXIR_NOINLINE consumeArrayOrdDocuments(OrdValueBatches& values,
                                            int64_t& missing_num, RequestMemTracker& tracker,
                                            std::string_view label, F& callback) {
  DistinctOrdValueBatches distinct(values, tracker, label);
  OrdValueBatches::Batch batch;
  while (distinct.next(batch)) {
    for (int32_t i = 0; i < batch.size; i++) callback(batch.docs[i], batch.ords[i]);
  }
  missing_num += values.missing();
}

// The consuming half of a walk: the caller's callback, once per decoded
// value, in a loop over each batch.
template <class F>
void consumeOrdValues(OrdValueBatches& values, int64_t& missing_num,
                      F& callback) {
  OrdValueBatches::Batch batch;
  while (values.next(batch)) {
    for (int32_t i = 0; i < batch.size; i++) {
      callback(batch.docs[i], batch.ords[i]);
    }
  }
  missing_num += values.missing();
}

// callback(int32_t docid, int64_t ord) is invoked once per value of each
// in-domain doc that has the field, in doc order; ord is the value's 0-based
// ord in `ordSpace` (OrdValueBatches). In-domain docs with no value bump
// missing_num. Mark the callback LUXIR_INLINE at the call site, as for
// forEachIntColValue: it is the body of the loop over each decoded batch.
template <class F>
void forEachOrdValue(DocSet* domain, OrdColReader& ordColReader,
                     const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                     int64_t& missing_num, F&& callback,
                     OrdColReader::ForEachOrdStats* stats = nullptr) {
  OrdValueBatches values(domain, ordColReader, ordSpace, maxDoc, false, stats);
  consumeOrdValues(values, missing_num, callback);
}

template <class F>
void LUXIR_NOINLINE forEachArrayOrdDocument(
    DocSet* domain, OrdColReader& column, const OrdMap::SegToGlobal& ordSpace,
    int32_t maxDoc, int64_t& missing_num, RequestMemTracker& tracker,
    std::string_view label, F&& callback) {
  OrdValueBatches values(domain, column, ordSpace, maxDoc, false, nullptr);
  consumeArrayOrdDocuments(values, missing_num, tracker, label, callback);
}

// Document membership per term. Pass the original callback straight through on
// the existing SET/single-valued path (the hot walk's inlining is sensitive).
template <class F>
void forEachOrdDocument(DocSet* domain, OrdColReader& column,
                        const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                        int64_t& missing_num, RequestMemTracker& tracker,
                        std::string_view label, F&& callback) {
  if (!column.multiArray() || !column.multiValued()) {
    forEachOrdValue(domain, column, ordSpace, maxDoc, missing_num, std::forward<F>(callback));
  } else {
    forEachArrayOrdDocument(domain, column, ordSpace, maxDoc, missing_num, tracker, label, std::forward<F>(callback));
  }
}

// One run of a run-encoded ord column met by a domain walk (forEachOrdRun):
// docs [begin, end) all hold one ord, and `count` (> 0) of them are in the
// domain. BITS runs read the domain's words (doc d at bit d, each word XORed
// with `invert`) and ARRAY runs hold the domain's docs in [begin, end).
struct OrdRun {
  enum class Kind : uint8_t { ALL, BITS, ARRAY };
  int32_t begin;
  int32_t end;
  int32_t count;
  Kind kind;
  const uint64_t* words = nullptr;
  uint64_t invert = 0;
  std::span<const int32_t> docs;

  // Bits [begin, end) of word `word`, both clipped to it.
  static uint64_t wordMask(int32_t word, int32_t begin, int32_t end) {
    int32_t lo = std::max(begin - (word << 6), 0);
    int32_t hi = std::min(end - (word << 6), 64);
    assert(lo < hi);
    return (hi == 64 ? ~0ULL : (1ULL << hi) - 1) & (~0ULL << lo);
  }

  // The set bits of (words XOR invert) in [begin, end), begin < end.
  static int32_t countBits(const uint64_t* words, uint64_t invert,
                           int32_t begin, int32_t end) {
    int32_t first = begin >> 6;
    int32_t last = (end - 1) >> 6;
    if (first == last) {
      return std::popcount((words[first] ^ invert) & wordMask(first, begin, end));
    }
    int32_t count = std::popcount((words[first] ^ invert) & (~0ULL << (begin & 63)));
    for (int32_t w = first + 1; w < last; w++) count += std::popcount(words[w] ^ invert);
    return count + std::popcount((words[last] ^ invert) & wordMask(last, begin, end));
  }

  // f(doc) for each in-domain doc of the run, ascending.
  template <class F>
  void forEachDoc(F&& f) const {
    if (kind == Kind::ALL) {
      for (int32_t doc = begin; doc < end; doc++) f(doc);
    } else if (kind == Kind::ARRAY) {
      for (int32_t doc : docs) f(doc);
    } else {
      for (int32_t w = begin >> 6; (w << 6) < end; w++) {
        for (uint64_t bits = (words[w] ^ invert) & wordMask(w, begin, end); bits != 0;
             bits &= bits - 1) {
          f((w << 6) + std::countr_zero(bits));
        }
      }
    }
  }

  // Writes the run's `count` in-domain docs to `out`, ascending, and up to 7
  // junk entries after them: a short run's docs are stored by eights, as a
  // loop that ends at each one mispredicts about once per run.
  void copyDocs(int32_t* out) const {
    if (kind != Kind::BITS) {
      forEachDoc([&](int32_t doc) LUXIR_INLINE { *out++ = doc; });
      return;
    }
    for (int32_t w = begin >> 6; (w << 6) < end; w++) {
      uint64_t bits = (words[w] ^ invert) & wordMask(w, begin, end);
      int32_t n = std::popcount(bits);
      for (int32_t i = 0; i < n; i += 8) {
        for (int32_t j = i; j < i + 8; j++, bits &= bits - 1) {
          out[j] = (w << 6) + std::countr_zero(bits);
        }
      }
      out += n;
    }
  }
};

// Adds a run's in-domain docs to `builder`: a whole run as a range.
inline void addOrdRun(DocSetBuilder& builder, const OrdRun& run) {
  if (run.kind == OrdRun::Kind::ALL) {
    builder.addRange(run.begin, run.end);
  } else if (run.kind == OrdRun::Kind::ARRAY) {
    builder.addSorted(run.docs);
  } else {
    run.forEachDoc([&](int32_t doc) LUXIR_INLINE { builder.add(doc); });
  }
}

// Whether forEachOrdRun walks `column`: a run-encoded, docid-indexed (so
// single-valued) column. Rank-indexed run columns are walked value by value:
// a run of value ranks is not a doc range, and for a multi-valued array
// column not even a count of docs.
inline bool ordRunWalk(const OrdColReader& column) {
  return column.runEncoded() && column.docIdIndexed() && !disableOrdRunWalksForTests;
}

// ordRunWalk from the field record, before opening the column.
inline bool ordRunColumn(const DecodedFieldRecord& field) {
  const auto* column = field.ordColumn();
  return column != nullptr && column->mode == field_parts::OrdMode::RUNS
      && column->indexing == field_parts::OrdIndexing::DOC_ID && !disableOrdRunWalksForTests;
}

// A run at a time: f(int64_t ord, const OrdRun& run) once per run of the
// column that meets the domain (or, with `complement`, the docs not in a
// bitset domain), in doc order, ord 0-based in `ordSpace`. In-domain docs
// without a value bump missing_num. Counting a run costs a popcount of the
// domain over its docs rather than a decode and an add per doc. Returns
// false having visited nothing unless ordRunWalk(column).
//
// An array domain with fewer docs than the column has runs is walked value
// by value instead: its docs rarely share a run, and the value walk's
// batched decode and mapping are cheaper per doc.
template <class F>
LUXIR_NOINLINE void walkOrdRuns(DocSet* domain, const OrdColReader& column,
                                const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                                int64_t& missing_num, F& f, bool complement);

template <class F>
LUXIR_INLINE inline bool forEachOrdRun(DocSet* domain, const OrdColReader& column,
                                       const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                                       int64_t& missing_num, F&& f, bool complement = false) {
  if (!ordRunWalk(column)) return false;
  if (domain != nullptr && domain->type == DocSet::Type::ARRAY && !complement
      && domain->card() < column.estimatedRuns()) {
    return false;
  }
  walkOrdRuns(domain, column, ordSpace, maxDoc, missing_num, f, complement);
  return true;
}

template <class F>
void walkOrdRuns(DocSet* domain, const OrdColReader& column,
                 const OrdMap::SegToGlobal& ordSpace, int32_t maxDoc,
                 int64_t& missing_num, F& f, bool complement) {
  assert(column.encodedValues() == maxDoc);
  if (ordRunWalksForTests != nullptr) ordRunWalksForTests->fetch_add(1, std::memory_order_relaxed);
  assert(!complement || (domain != nullptr && domain->type != DocSet::Type::ARRAY));
  if (maxDoc == 0) return;
  OrdColReader::RunCursor cursor(column);
  auto emit = [&](const OrdRun& run) LUXIR_INLINE {
    if (cursor.value == 0) {
      missing_num += run.count;
      return;
    }
    int64_t local = (int64_t)cursor.value - 1;
    f(ordSpace.bits == 0 ? local : ordSpace.globalOrd(local), run);
  };
  if (domain == nullptr) {
    cursor.seek(0);
    for (;;) {
      emit(OrdRun{(int32_t)cursor.begin, (int32_t)cursor.end,
                  (int32_t)(cursor.end - cursor.begin), OrdRun::Kind::ALL, nullptr, 0, {}});
      if (cursor.end >= maxDoc) break;
      cursor.next();
    }
    return;
  }
  if (domain->type == DocSet::Type::ARRAY) {
    std::span<int32_t> docs = ((ArrDocSet*)domain)->docs();
    const int32_t* next = docs.data();
    const int32_t* last = next + docs.size();
    while (next != last) {
      cursor.seek(*next);
      int32_t end = (int32_t)cursor.end;
      const int32_t* stop = next + 1 != last && next[1] < end
          ? screaming::gallopLowerBound(next + 1, last, end) : next + 1;
      emit(OrdRun{*next, end, (int32_t)(stop - next), OrdRun::Kind::ARRAY,
                  nullptr, 0, {next, stop}});
      next = stop;
    }
    return;
  }
  const uint64_t* words = ((BitDocSet*)domain)->bits().words;
  uint64_t invert = complement ? ~0ULL : 0;
  int32_t doc = 0;
  while (doc < maxDoc) {
    // The first domain doc at or after `doc`, skipping empty words.
    int32_t w = doc >> 6;
    uint64_t word = (words[w] ^ invert) & (~0ULL << (doc & 63));
    if (word == 0) {
      doc = (w + 1) << 6;
      continue;
    }
    doc = (w << 6) + std::countr_zero(word);
    if (doc >= maxDoc) break;
    cursor.seek(doc);
    int32_t end = (int32_t)cursor.end;
    emit(OrdRun{doc, end, OrdRun::countBits(words, invert, doc, end),
                OrdRun::Kind::BITS, words, invert, {}});
    doc = end;
  }
}

// The complement of a partial domain, as a pool-backed bitset over maxDoc.
inline FixedBitSet complementBits(const DomainView& view, MemPool& pool) {
  assert(view.domain != nullptr && view.compCard > 0);
  size_t numWords = FixedBitSet::sizeInWords(view.maxDoc);
  auto* words = (uint64_t*)pool.alloc(numWords * sizeof(uint64_t),
                                      alignof(uint64_t));
  if (view.bits != nullptr) {
    // Liveness and every DocSetBuilder output are sized at maxDoc.
    assert(view.bits->size() == view.maxDoc);
    for (size_t i = 0; i < numWords; i++) words[i] = ~view.bits->words[i];
  } else {
    std::memset(words, 0xff, numWords * sizeof(uint64_t));
    for (int32_t doc : view.arr->docs()) {
      words[(uint32_t)doc >> 6] &= ~(1ULL << ((uint32_t)doc & 63));
    }
  }
  int32_t trailing = view.maxDoc & 63;
  if (trailing != 0) {
    words[numWords - 1] &= (1ULL << trailing) - 1;
  }
  return FixedBitSet(words, view.maxDoc);
}

// Walk the complement of a resolved facet domain over the ord column. Bitset
// domains drive the shared adaptive machinery through inverted word reads, so
// no second bitset is materialized. Array domains (reachable only when a
// complement strategy is forced; the cost model never picks complement for a
// sparse domain) expand dense complement words into the pool first. ords are
// the segment's own 0-based term ords: complement counts stage against the
// segment's docFreqs.
template <class F>
void forEachComplementOrdValue(DomainView& view, MemPool& pool,
                               OrdColReader& ordColReader,
                               int64_t& missing_num, RequestMemTracker& tracker,
                               std::string_view label, F&& callback) {
  assert(view.domain != nullptr && view.compCard > 0);
  if (view.bits == nullptr) {
    BitDocSet complement(complementBits(view, pool), view.compCard);
    forEachOrdDocument(&complement, ordColReader, OrdMap::SegToGlobal::identity(),
                    view.maxDoc, missing_num, tracker, label, std::forward<F>(callback));
    return;
  }
  // Word-wise inversion reads the domain's whole word array, so it must cover
  // the same doc space (liveDocs and every DocSetBuilder output are sized at
  // maxDoc).
  assert(view.bits->size() == view.maxDoc);
  OrdValueBatches values(view.domain, ordColReader,
                         OrdMap::SegToGlobal::identity(), view.maxDoc, true,
                         nullptr);
  if (ordColReader.multiArray() && ordColReader.multiValued()) {
    consumeArrayOrdDocuments(values, missing_num, tracker, label, callback);
  } else {
    consumeOrdValues(values, missing_num, callback);
  }
}

// forEachOrdRun over the complement of a partial domain (as
// forEachComplementOrdValue), in the segment's own 0-based term ords.
template <class F>
bool forEachComplementOrdRun(DomainView& view, MemPool& pool,
                             OrdColReader& column, int64_t& missing_num, F&& f) {
  assert(view.domain != nullptr && view.compCard > 0);
  if (!ordRunWalk(column)) return false;
  if (view.bits == nullptr) {
    BitDocSet complement(complementBits(view, pool), view.compCard);
    return forEachOrdRun(&complement, column, OrdMap::SegToGlobal::identity(),
                         view.maxDoc, missing_num, std::forward<F>(f));
  }
  assert(view.bits->size() == view.maxDoc);
  return forEachOrdRun(view.domain, column, OrdMap::SegToGlobal::identity(),
                       view.maxDoc, missing_num, std::forward<F>(f), true);
}

// forEachComplementOrdRun for a staging count: add(localOrd, count) per run,
// out of line so the caller's value walk keeps its own code.
template <class Add>
LUXIR_NOINLINE void stageComplementRuns(DomainView& view, MemPool& pool, OrdColReader& column,
                                        int64_t& missing_num, Add add) {
  [[maybe_unused]] bool walked = forEachComplementOrdRun(
      view, pool, column, missing_num,
      [&](int64_t localOrd, const OrdRun& run) LUXIR_INLINE { add(localOrd, run.count); });
  assert(walked);
}

}
