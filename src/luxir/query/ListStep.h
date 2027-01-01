// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>

#include "Query.h"
#include "luxir/search/SegDoc.h"

namespace luxir {

class OpRecord;
struct ParseContext;
struct SimpleQueryWords;
struct SpellingChoice;
class TypoQuery;

// The query of a list at the root of a request can have steps: while the list
// has too few results, it runs again with the next one. The request keeps this
// until its end, so that a step can build on what an earlier one has found.
struct ListStep {
  // Fewer results than this open a gate. 0 is never, and nullopt always.
  using Threshold = std::optional<int64_t>;

  struct OpenQuote {
    static constexpr int64_t DEPTH = 64;
    static constexpr int64_t MAX_DEPTH = 64 * DEPTH;
    Query* words = nullptr;  // including the instant query's score factors
    const SimpleQueryWords* analyzed = nullptr;
  };

  struct QuoteCheck {
    segdoc doc;
    bool confirmed;
  };

  struct QuoteRow {
    segdoc doc = {0, 0};
    float score = 0;
  };

  // What a next step may add. The gates read the same count, each on its own, and
  // the next step runs if any of them opens.
  struct Gate {
    Threshold below = 0;
    std::string_view setting = {};  // that the threshold is from, if there are several
    // Behind the documents of step 0 come all that it adds, and the others keep their scores to
    // the last bit.
    bool behindFirst = false;

    bool mayOpen() const { return below.value_or(1) > 0; }
  };
  using Gates = std::array<Gate, 2>;
  static bool mayOpen(const Gates& gates) { return std::ranges::any_of(gates, &Gate::mayOpen); }

  const std::string_view name;  // of the list
  int32_t step = 0;
  std::array<int32_t, 2> advances{};  // how often each gate has opened
  bool foundNone = false;  // step 0 had no results
  int64_t quoteDepth = OpenQuote::DEPTH;  // Zero once the tries are done.
  std::span<const QuoteCheck> quoteChecks = {};  // First try's checks, by document.
  bool caretBeginning = false;  // use the reading from the retry in every later round
  // finishOpenQuote saves the page here. parseTopDocs plans its count round,
  // and fillQueryTopNResponse emits the saved rows.
  std::optional<std::span<QuoteRow>> confirmedQuoteRows = {};

  // What each parse of the query finds out about the step.

  Gates gates = {};  // none may open in the last step
  // The highest number that a gate asks for, or 0 if none counts: from there on the
  // count tells nothing more. Results are what `found` counts: groups under collapse,
  // what the cap leaves under diversify.
  int64_t enough = 0;
  // How many queries asked for the step. Only one can have steps.
  int32_t takers = 0;
  bool caretRetry = false;  // this round can run once more with the caret value as a beginning
  // The query whose words documents may lack some of in this step, or null if
  // they must have them all: the query with the steps, or a part of it that all
  // documents of the list match. Whoever builds the step sets it (see ListFront).
  const TypoQuery* words = nullptr;
  OpenQuote openQuote = {};

  // What the steps hand on.

  // Work that later steps build on charges its budget and reports here. The
  // record of the operation has only what the last step did. Set for a list
  // whose query has steps.
  OpRecord* record = nullptr;
  // What has been chosen for typed words, for each query that has some.
  SpellingChoice* spellings = nullptr;
  // The documents that the list had in step 0, ascending. Unset until that step
  // has ended, and where the list does not have them all: with groups, a cap or
  // no page.
  std::optional<std::span<const segdoc>> first = {};
  // Where `first` stays unset: what matches these documents, and none that the
  // list has only now. Planned and prepared in step 0.
  Query::SegmentSource* firstSource = nullptr;

  // Before each parse of the query.
  void startParse() {
    setGates({});
    takers = 0;
    caretRetry = false;
    words = nullptr;
    openQuote = {};
  }
  void setGates(const Gates& next) {
    gates = next;
    enough = 0;
    for (const auto& gate : gates) enough = std::max(enough, gate.below.value_or(0));
  }
  // After each parse, how many scores the query of the list adds up. A sum of more than two
  // depends on their order, which follows from what each of them costs in a step.
  void addsUp(size_t scores) {
    if (scores > 2) for (auto& gate : gates) gate.behindFirst = false;
  }
  bool mayAdvance() const { return caretRetry || mayOpen(gates); }
  // False for the query that has only one form.
  bool any() const { return step != 0 || caretBeginning || mayAdvance(); }
};

// Where a query with steps finds those of its list. It is handed on to every
// child that all documents of the list must match. Any other query has only
// its fixed form, because of `fixed`.
struct StepSlot {
  ListStep* list = nullptr;
  std::string_view fixed = "steps need a path of required clauses, without min_match";
  bool required = false;  // every result of the list matches this query

  static constexpr int32_t MAX_STEPS = 16;

  // One form of a query with steps. A step that another one may follow has a gate
  // that may open, and so does the fixed form of a query that would have several steps.
  struct Form {
    Query* query;
    ListStep::Gates gates = {};
  };
  // Builds a query with steps: `make` gets the list with the step to build, or
  // null for the fixed form, which explain calls `fixedForm`. A query whose own
  // setting turns steps off is built without this.
  Query* build(ParseContext& context, std::string_view type, std::string_view fixedForm,
               std::function_ref<Form(ListStep* list)> make) const;
};

} // namespace luxir
