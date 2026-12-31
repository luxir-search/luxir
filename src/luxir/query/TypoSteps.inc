// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

TypoSteps::TypoSteps(ParseContext& context, const TypoQuery::Relax& relax, ListStep* list, bool expanded)
    : context(context), relax(relax), list(list), expanded(expanded),
      omissions(!list || list->advances[MISSING] == 0 ? 0
          : relax.missingBelow ? list->advances[MISSING] : relax.maxMissing), choice(list ? &list->spellings : nullptr) {}

Query* TypoSteps::build(ParseContext& context, const StepSlot& steps, std::string_view type, const TypoQuery::Relax& relax,
                        std::function_ref<Query*(TypoSteps& queries)> make) {
  auto validate = [&](ListStep::Threshold threshold, std::string_view name) {
    if (threshold.value_or(0) < 0) {
      throw RequestError(std::format("{} 'relax.{}' got {}. Use a count of 0 or more, or 'always'.", type, name, *threshold));
    }
  };
  validate(relax.typosBelow, "typos_below");
  validate(relax.missingBelow, "missing_below");
  if (relax.maxMissing < 0 || relax.maxMissing > TypoQuery::MAX_OMISSIONS) {
    throw RequestError(std::format("{} 'relax.max_missing' got {}. Use 0, 1, or 2.", type, relax.maxMissing));
  }
  bool always = !relax.typosBelow;
  if ((always || relax.typosBelow == 0) && (relax.missingBelow == 0 || relax.maxMissing == 0)) {
    TypoSteps only(context, relax, nullptr, always);
    return make(only);
  }
  return steps.build(context, type, "all words with any correction", [&](ListStep* list) -> StepSlot::Form {
    TypoSteps queries(context, relax, list, !list || always || list->advances[TYPOS] != 0);
    Query* query = make(queries);
    return {query, queries.gates};
  });
}

Query* TypoSteps::add(const TypedWords& typed, float tie, int32_t minMatch, int32_t minRemaining, const TypedLayout* layout,
                      const TypedProximity* proximity) {
  assert(minRemaining < 0 || minMatch == 0);
  SpellingChoice* chosen = nullptr;
  if (list) {
    if (!*choice) *choice = context.pool.make<SpellingChoice>(list->record->budget, *list->record);
    chosen = *choice;
    assert(!chosen->typed || chosen->isFor(typed));
    choice = &chosen->next;
  }
  int32_t missing = minRemaining < 0 ? 0 : std::min(relax.maxMissing, (int32_t)typed.places.size() - minRemaining);
  bool widens = typed.rules.loosest == Reading::CORRECTED || std::ranges::any_of(typed.words, [&](const auto& word) {
    return typed.rules.loosest == Reading::SPACING && word.unfinished && !word.strict
        && word.kind == TypedWords::Word::Kind::TYPED && word.form.size() > 2
        && !typed.corrections((size_t)word.group).spacingOff;
  });
  bool first = !list || list->step == 0;
  if (first && widens && relax.typosBelow) gates[TYPOS].below = relax.typosBelow;
  if (omissions < missing && (first || omissions > 0)) gates[MISSING].below = relax.missingBelow;

  TypedWords ofStep = typed;
  if (!expanded) ofStep.rules.loosest = std::min(typed.rules.loosest, Reading::SPACING);
  else if (widens) {
    // With letters off this only admits the deferred splits (see TypedWords::Rules).
    assert(typed.rules.loosest == Reading::CORRECTED || typed.rules.corrections.off);
    ofStep.rules.loosest = Reading::CORRECTED;
    // Not if the first results have all corrections: then none of those helps.
    ofStep.rules.likelyFree = list && list->advances[TYPOS] != 0 && list->foundNone
        && typed.rules.factors.readings[(size_t)Reading::CORRECTED] < 1.0f;
  }
  int32_t allowance = std::min(omissions, missing);
  if (allowance > 0 && relax.drop != TypoQuery::Relax::Drop::ANY) {
    auto places = context.pool.make_span<TypedWords::Place>(typed.places.size());
    std::ranges::copy(typed.places, places.begin());
    auto limit = [&](auto ordered) {
      int32_t free = 0;
      for (auto& place : ordered) {
        if (!place.needed) place.needed = free++ >= allowance;
      }
    };
    if (relax.drop == TypoQuery::Relax::Drop::FIRST) limit(places);
    else limit(places | std::views::reverse);
    ofStep.places = places;
  }
  auto* query = context.pool.make<TypoQuery>(ofStep, tie, minMatch, allowance, chosen, layout, proximity);
  if (list && (query->getOmissions() > 0 || query->omitEntirely())) {
    assert(!list->words);
    list->words = query;
  }
  return query;
}
