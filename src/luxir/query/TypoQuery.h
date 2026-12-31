// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <functional>
#include <optional>

#include "ListStep.h"
#include "Query.h"
#include "Spellings.h"

namespace luxir {

struct TypedLayout;
struct TypedProximity;
class FieldResolver;

// Documents that have some typed words, or what may stand for them: other
// spellings, and neighbors written as one word (see Spellings).
//
// Each word is a place, to be covered once: by an edge of its own or by one that
// covers it and its neighbors. An edge scores as a dis_max of the fields, each
// with its best spelling. Edges that cover every place once are added, times the
// factor of the reading that allows all their spellings. Where words may be
// missing there is no reading of the whole, so each edge takes its own best one.
// A document has the score of its best edges and reading. None are listed for
// that: it is the best path over the places.
//
// If some may be omitted, documents that have all words are joined by others that lack as
// few as possible. These score as where words may be missing, times the factor for
// missing words for each place that they lack.
class TypoQuery final : public Query {
public:
  static constexpr int32_t MAX_OMISSIONS = 2;

  // What a list does to find more, see TypoSteps. Always is in the first step for
  // corrections. For missing words it is in the second, with all that may be missing:
  // documents that lack one stand behind those of the first.
  struct Relax {
    enum class Drop { ANY, LAST, FIRST };

    ListStep::Threshold typosBelow = 20;
    ListStep::Threshold missingBelow = 20;
    int32_t maxMissing = MAX_OMISSIONS;
    Drop drop = Drop::ANY;
  };

private:
  TypedWords typed;
  float tie;
  int32_t minMatch;
  int32_t omissions;
  int32_t needed;  // places
  SpellingChoice* choice;
  const TypedLayout* layout;
  const TypedProximity* proximity;

public:
  // Look for windows to pass over whatever that costs.
  static inline bool lookAheadForTests = false;
  static inline bool exhaustiveProximityForTests = false;
  // Price every document in full that is dropped for a floor, and throw if it could be a hit.
  static inline bool checkDropsForTests = false;
  static inline bool disableCandidateConjunctionsForTests = false;

  class Scorer : public Query::Scorer {
  public:
    // How the current document's words were read, if all of them have to match.
    virtual std::optional<Reading> reading() = 0;
    // How many places the current document lacks, of those that may be omitted.
    virtual int32_t lacks() = 0;
    // Pass over the documents that lack a word. Before the first one is asked for.
    virtual void onlyComplete() = 0;
  };

  // minMatch is how many places have to be covered, or 0 for all of them. Only then may a
  // document lack some nevertheless, as many as omissions says. It always has the needed
  // ones, and one at least.
  TypoQuery(const TypedWords& typed, float tie, int32_t minMatch, int32_t omissions = 0,
            SpellingChoice* choice = nullptr, const TypedLayout* layout = nullptr,
            const TypedProximity* proximity = nullptr);

  const TypedWords& getTyped() const { return typed; }
  const TypedLayout* getLayout() const { return layout; }
  const TypedProximity* getProximity() const { return proximity; }
  bool hasPositionalPrices() const noexcept override { return proximity != nullptr; }
  static void requireProximityPositions(IndexReader& reader, std::string_view name);
  static void noteProximity(FieldResolver& resolver, IndexReader& reader, const TypedWords& words,
                            const TypedProximity& proximity);

  // One field has nothing to blend, and blended with itself it can round below its own score.
  float getTie() const { return typed.fields.size() > 1 ? tie : 0.0f; }
  int32_t requiredPlaces() const {
    int32_t n = (int32_t)typed.places.size();
    return minMatch <= 0 ? n : std::clamp(minMatch, needed, n);
  }
  // How many places a document may lack.
  int32_t getOmissions() const {
    return std::min(omissions, (int32_t)typed.places.size() - std::max(needed, 1));
  }
  // The enclosing Boolean query supplies the required scoring match.
  bool omitEntirely() const { return needed == 0 && omissions >= (int32_t)typed.places.size(); }

  // Chosen once per request, for every weight.
  const Spellings& spellings(Context& context) const;

  bool equalsSameKind(const Query& other) const override;
  uint64_t hashImpl() const override;
  void validateLogicalImpl(PlanningContext& context, float multiplier = 1.0f) const override;
  FilterKeyScope appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const override;
  void declareReads(ReadDeclarer&, PlanningContext&, int32_t, float) const override;
  Query::Weight* createWeight(Context& context, int32_t flags, float multiplier = 1.0f) override;
  void visitImpl(QueryVisitor& visitor, Context& context, float boost) const override;
  bool recoverableAsPredicate() const noexcept override { return true; }
};

// The typo queries of a query that relaxes. They go on together: all are in the step of
// the list, and there is a next one if any of them has another form there. Each step
// makes the same ones in the same order.
class TypoSteps {
  ParseContext& context;
  const TypoQuery::Relax& relax;
  // Null for a query with one form, or in a place without steps.
  ListStep* list;
  bool expanded;      // with every correction
  int32_t omissions;  // the most that a document may lack in this step
  SpellingChoice** choice;  // of the next query
  static constexpr size_t TYPOS = 0, MISSING = 1;
  ListStep::Gates gates{{{0, "typos_below"}, {0, "missing_below", true}}};

  TypoSteps(ParseContext& context, const TypoQuery::Relax& relax, ListStep* list, bool expanded);

public:
  // The query that `make` builds of the ones it adds: in the step of its list, or all words
  // with any correction where `steps` has no list. If it has only one form, that is the same
  // everywhere.
  static Query* build(ParseContext& context, const StepSlot& steps, std::string_view type, const TypoQuery::Relax& relax,
                      std::function_ref<Query*(TypoSteps& queries)> make);

  // See TypoQuery. Documents may lack words of one query only, one that needs all places.
  Query* add(const TypedWords& typed, float tie, int32_t minMatch, int32_t minRemaining, const TypedLayout* layout = nullptr,
             const TypedProximity* proximity = nullptr);
};

} // namespace luxir
