// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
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
struct SpellingChoice;
class TypoQuery;

// The query of a list at the root of a request can have steps: while the list
// has too few results, it runs again with the next one. The request keeps this
// until its end, so that a step can build on what an earlier one has found.
struct ListStep {
  const std::string_view name;  // of the list
  int32_t step = 0;

  // What each parse of the query finds out about the step.

  // From how many results on the list is content with this step; 0 for the
  // last one. Results are what `found` counts: groups under collapse, what the
  // cap leaves under diversify.
  int64_t enough = 0;
  // How many queries asked for the step. Only one can have steps.
  int32_t takers = 0;
  // The query whose words documents may lack some of in this step, or null if
  // they must have them all: the query with the steps, or a part of it that all
  // documents of the list match. Whoever builds the step sets it (see ListFront).
  const TypoQuery* words = nullptr;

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
  // Only reached from an empty list. The final response can report whether
  // this step produced results with the caret word allowed to be missing.
  int32_t withoutCaretFrom = -1;
  bool caretOmitted = false;
  // Where `first` stays unset: what matches these documents, and none that the
  // list has only now. Planned and prepared in step 0.
  Query::SegmentSource* firstSource = nullptr;

  // Before each parse of the query.
  void startParse() {
    enough = 0;
    takers = 0;
    words = nullptr;
  }
  // False for the query that has only one form.
  bool any() const { return step != 0 || enough != 0; }
};

// Where a query with steps finds those of its list. It is handed on to every
// child that all documents of the list must match. Any other query has only
// its fixed form, because of `fixed`.
struct StepSlot {
  ListStep* list = nullptr;
  std::string_view fixed = "steps need a path of required clauses, without min_match";

  static constexpr int32_t MAX_STEPS = 16;

  // One form of a query with steps. A step that another one follows sets
  // `enough` (see ListStep), and so does the fixed form of a query that would
  // have several steps.
  struct Form {
    Query* query;
    int64_t enough = 0;
  };
  // Builds a query with steps: `make` gets the list with the step to build, or
  // null for the fixed form, which explain calls `fixedForm`. A query whose own
  // setting turns steps off is built without this.
  Query* build(ParseContext& context, std::string_view type, std::string_view fixedForm,
               std::function_ref<Form(ListStep* list)> make) const;
};

} // namespace luxir
