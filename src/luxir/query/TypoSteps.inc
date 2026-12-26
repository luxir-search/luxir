// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

TypoSteps::TypoSteps(ParseContext& context, const TypoQuery::Relax& relax, ListStep* list, int32_t step)
    : context(context), relax(relax), list(list), step(step), choice(list ? &list->spellings : nullptr) {}

Query* TypoSteps::build(ParseContext& context, const StepSlot& steps, std::string_view type, const TypoQuery::Relax& relax,
                        std::function_ref<Query*(TypoSteps& queries)> make) {
  if (relax.below < 0) throw RequestError(std::format("{}: relax.below must not be negative (got {})", type, relax.below));
  if (relax.missing < 0 || relax.missing > TypoQuery::MAX_OMISSIONS) {
    throw RequestError(std::format("{}: relax.missing must be between 0 and {} (got {})", type, TypoQuery::MAX_OMISSIONS,
                                   relax.missing));
  }
  if (relax.below == 0) {
    TypoSteps first(context, relax, nullptr, 0);
    return make(first);
  }
  return steps.build(context, type, "all words with any correction", [&](ListStep* list) -> StepSlot::Form {
    TypoSteps queries(context, relax, list, list ? list->step : 1);
    Query* query = make(queries);
    if (list && !queries.goesOn && queries.mayOmitCaret && list->withoutCaretFrom < 0) {
      list->withoutCaretFrom = list->step + 1;
      return {query, 1};
    }
    return {query, queries.goesOn ? relax.below : 0};
  });
}

Query* TypoSteps::add(const TypedWords& typed, float tie, int32_t minMatch, bool mayLack, const TypedLayout* layout,
                      const TypedProximity* proximity) {
  assert(!mayLack || minMatch == 0);
  SpellingChoice* chosen = nullptr;
  if (list) {
    if (!*choice) *choice = context.pool.make<SpellingChoice>(list->record->budget, *list->record);
    chosen = *choice;
    assert(!chosen->typed || chosen->isFor(typed));
    choice = &chosen->next;
  }
  bool withoutCaret = list && list->step == list->withoutCaretFrom;
  auto form = [&](int32_t step, int32_t missing) {
    TypedWords ofStep = typed;
    if (step == 0) {
      ofStep.rules.loosest = std::min(typed.rules.loosest, Reading::SPACING);
      ofStep.rules.correctAbsentCaret = typed.rules.loosest == Reading::CORRECTED;
    }
    if (withoutCaret && mayLack) {
      auto places = context.pool.make_span<TypedWords::Place>(typed.places.size());
      std::ranges::copy(typed.places, places.begin());
      for (auto& place : places) {
        if (place.caret) place.needed = false;
      }
      ofStep.places = places;
    }
    return context.pool.make<TypoQuery>(ofStep, tie, minMatch, std::min(step, missing), chosen, layout, proximity);
  };
  int32_t missing = mayLack ? relax.missing : 0;
  auto hasNext = [&](int32_t from) {
    if (from == 0 && (typed.rules.loosest == Reading::CORRECTED || typed.rules.correctAbsentCaret)) return true;
    if (from >= missing) return false;
    int32_t needed = (int32_t)std::ranges::count_if(typed.places, [](const auto& place) { return place.needed; });
    return from < (int32_t)typed.places.size() - std::max(needed, 1);
  };
  if (!list) {
    goesOn |= hasNext(0);
    return form(step, 0);
  }
  auto* query = form(step, missing);
  if (!withoutCaret) {
    // A step that cannot find more is left out, and so are those behind it.
    bool more = hasNext(step);
    goesOn |= more;
    if (!more && missing > 0 && typed.places.size() > 1) {
      mayOmitCaret |= std::ranges::any_of(typed.places, [](const auto& place) { return place.caret; });
    }
  }
  if (query->getOmissions() > 0) {
    assert(!list->words);
    list->words = query;
  }
  return query;
}
