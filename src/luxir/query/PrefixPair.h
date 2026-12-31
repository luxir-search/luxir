// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>

#include "PrefixFrequencyStats.h"
#include "Query.h"

namespace luxir {

class WordRowsSearch;

// The documents of a segment that have a split or a row of letters, once somebody has read
// them all: the count for which it was chosen, or of a begun split the first reader who was to
// see most of them. The readers of a list share them, and so do its steps. Those of a row are
// shared with other requests by the filter cache.
class PairDocs {
  std::mutex making;
  std::shared_ptr<DocSet> docs;
  std::atomic<DocSet*> made{nullptr};
  RequestMemTracker* memory = nullptr;
  size_t charged = 0;

  DocSet* publish(RequestMemTracker& tracker, std::shared_ptr<DocSet> all, size_t charge);

public:
  ~PairDocs();
  static std::span<PairDocs> make(Query::Context& context, size_t count);

  DocSet* get() const { return made.load(std::memory_order_acquire); }

  // Somebody else keeps them for as long as the request lives.
  void borrow(DocSet* pinned) { made.store(pinned, std::memory_order_release); }

  // For somebody who keeps them longer than this request. Null if nobody has read them for it.
  std::shared_ptr<DocSet> share() {
    std::lock_guard lock(making);
    return docs;
  }

  // Both return null if the request has no memory for them.
  DocSet* keep(RequestMemTracker& tracker, std::shared_ptr<DocSet> all);
  DocSet* getOrMake(RequestMemTracker& tracker, int32_t maxDoc, std::function_ref<std::unique_ptr<DocSet>()> make);
};

// The postings of a begun split.
struct PairSize {
  TermFreqStats ends = {};  // the terms that the second half begins, in all of the segment
  int32_t leftDocs = 0;
  int64_t leftPositions = 0;
};

// What a split or a row was found to have in one field, by segment.
struct CountedSplit {
  struct Segment {
    PairSize size;  // of a begun split
    PairDocs docs;
  };

  std::span<const int32_t> upper;  // documents
  std::span<Segment> segments = {};

  DocSet* docs(int32_t ord) const { return segments.empty() ? nullptr : segments[(size_t)ord].docs.get(); }
};

// The exact positional prefix reader for a split or an open quote. The
// sample ranges are individual postings blocks of the split's left term.
class PrefixPair {
public:
  struct Range {
    int32_t from, to;
  };

  // The documents that a match with the pair can be, for whoever has more to go by: it has one of
  // so many other places that lead.
  class Domain {
  public:
    static constexpr size_t MOST_LEADS = 3;

    // How many there are at most, for the price of reading them. All of the segment if it cannot
    // tell them.
    virtual int64_t most(IndexReader::Segment& segment, size_t leads) const = 0;
    // Null if the request has no memory for them.
    virtual DocSet* docs(IndexReader::Segment& segment, size_t leads) = 0;

  protected:
    ~Domain() = default;
  };

  // How the documents are found, for tests. AUTO keeps those that were counted, and else
  // chooses by the price.
  enum class Docs { AUTO, WINDOWS, WHOLE, IN_DOMAIN };
  static inline Docs docsForTests = Docs::AUTO;

  // So many positions at a time, or four times as many when that holds the whole pair.
  // A single document can exceed either bound.
  static inline size_t mostPositions = 1 << 18;

  // The left term has the given size in the ranges. With a domain, only its documents.
  static std::unique_ptr<DocSet> read(IndexReader::Segment& segment, const DecodedFieldRecord& field,
      std::string_view left, std::string_view right, std::span<const Range> ranges, const PairSize& size,
      RequestMemTracker& tracker, DocSet* domain = nullptr);

  // Check an analyzed open quote in ascending segment-local documents. There is at least
  // one finished term, and positions includes the coordinate of the prefix at the end.
  // Emits the matching documents in order.
  static void checkQuote(const IndexReader& reader, IndexReader::Segment& segment, const DecodedFieldRecord& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
      std::span<const int32_t> docs, WordRowsSearch& rows, RequestMemTracker& tracker,
      std::function_ref<void(int32_t)> found);

  // Reads a begun split forward, for one consumer: in windows, or all that he can want at once as
  // soon as that costs less than the windows ahead.
  class Reader {
  public:
    // The documents that have the split, or null as long as windows are cheaper. A match with it
    // has one of so many other places from now on, and of no more later. Without any the
    // documents can be all that are left.
    virtual DocSet* settle(size_t leads) = 0;
    // The documents of [from, to) in ascending order, or those that are possible, which gives the
    // first one from a document on. The last range can be asked for again.
    virtual void read(int32_t from, int32_t to, std::function_ref<int32_t(int32_t)> possible,
                      std::function_ref<void(int32_t)> found) = 0;

  protected:
    ~Reader() = default;
  };

  // A begun split of one field, as it was counted. Its readers share the sets that they read.
  class Split {
  public:
    CachedFieldInfo& field;
    std::string_view left, right;
    CountedSplit counted;
    Domain* domain;  // null if there is none
    RequestMemTracker& memory;
    std::span<PairDocs> inDomain;  // by segment and leads

    Split(Query::Context& context, CachedFieldInfo& field, std::string_view left, std::string_view right,
          const CountedSplit& counted, Domain* domain = nullptr);

    // Null if no document has it.
    Reader* open(MemPool& pool, IndexReader::Segment& segment, const Query::Demand& demand);
  };

  static Query::Weight* phraseWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
      std::span<const PrefixUseStats::Segment> frequencies, int64_t prefixDocFreq, int32_t flags, float multiplier);
};

}  // namespace luxir
