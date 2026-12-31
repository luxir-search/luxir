// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "luxir/search/Collapse.h"
#include "luxir/search/MergeableCollector.h"

namespace luxir {

// The documents of a list that have all words, where others may lack some (see
// ListStep::words). They compete freely, but those that were in the list in its first step
// are guarded: one that lacks a word comes after the last of them, whatever their scores.
// All documents compete behind this line. It is a matter of documents: in a list of groups
// one that is not the first of its group sets it as well. A list by a field compares the
// missing words itself (see MatchKeys), and wants only the number of these documents.
//
// The list is collected like any other one, whatever is around the query that has the
// words, and that gives its counts and the domains of its operations. If the documents
// of its first step are known, the ranked prefix follows from that. If one missed the ranked
// rows and a ranked row lacks a word, collect the documents with all words as far as the line.
// If the first step's documents are not known, or the list is not one of documents by score,
// all documents with all words are collected beside the list. The scores
// are the final ones in both, so what else decides on the rank of the last guarded
// document moves the line with it.
class ListFront : public MergeableData {
public:
  struct Row {
    float score;
    segdoc doc;
    size_t slot;
  };

  // The rows of the list, as a collector gives them.
  struct Rows {
    struct Groups {
      std::vector<CollapseKey> keys;
      int64_t total = 0;

      int64_t totalGroups() const { return total; }
    };

    std::vector<Row> rows;
    std::unique_ptr<Groups> groups;  // null for a list of documents
    int64_t hits = 0;

    std::span<Row> sort() { return rows; }
    int64_t totalHits() const { return hits; }
  };

private:
  std::optional<Row> line;  // the last guarded document, by score
  Rows prefix;

  static bool isBefore(const Row& a, const Row& b) { return a.score == b.score ? a.doc < b.doc : a.score > b.score; }

public:
  const std::unique_ptr<MergeableCollector> hits;
  int64_t counted = 0;  // these documents, in all segments of a list of documents
  bool tallyIncomplete = false;

  explicit ListFront(MergeableCollector* hits) : hits(hits) {}

  // Whether the line moves if this document is guarded.
  bool isBehind(float score, segdoc doc) const { return !line || isBefore(*line, {score, doc, 0}); }
  void addGuarded(float score, segdoc doc) {
    if (isBehind(score, doc)) line = {score, doc, 0};
  }

  const std::optional<Row>& lastGuarded() const { return line; }

  static ListFront* merge(ListFront* a, ListFront* b) {
    if (MergeableCollector::merge(a->hits.get(), b->hits.get()) == b->hits.get()) std::swap(a, b);
    if (b->line) a->addGuarded(b->line->score, b->line->doc);
    a->counted += b->counted;
    a->tallyIncomplete |= b->tallyIncomplete;
    return a;
  }

  /// What the list's count is for these documents alone.
  int64_t found() const;

  /// The first rows of the list: these documents as far as the line, and then what the
  /// list has beside them. They stay valid with this object.
  Rows& prefixOf(MergeableCollector& list, int64_t rowsToKeep);
};

} // namespace luxir
