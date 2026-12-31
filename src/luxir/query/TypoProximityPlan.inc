// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Shape shared by all segment scorers. The weight prepares this alongside its
// ordinary alternatives, using their admission and their BM25 statistics.
struct ProximityPlan {
  struct Field {
    const IndexReader::FrequentWords* frequent = nullptr;
    float factor = 0.0f;
    closeness::RunShares shares;
    float wholeShare = 0.0f;  // Uncombined setting for explain.
    bool ends = false;
    // Begun occurrences follow the schema so rewriting segments does not
    // change their eligibility. Complete coverage separately enables shares.
    bool begun = false;
    bool hasBegun = false;
  };

  struct Alternative {
    const Spelling* spelling;
    ClosenessLabel label;
    int32_t changes;
    bool original;
  };

  struct Edge {
    std::span<const Alternative> alternatives;
    std::span<const TypedLayout::Word> geometry;
  };

  const IndexReader& reader;
  WordRowsSearch& wordRows;
  RequestMemTracker& memory;
  std::span<Field> fields;
  std::span<const Edge> edges;
  float weight = 1.0f;

  static bool hasPositions(IndexReader::FieldSegments info) {
    for (size_t i = 0; i < info.size(); ++i) {
      const auto* record = info.at(i);
      if (record && record->docsWithField && !FieldType::hasPositions(record->flags)) return false;
    }
    return true;
  }

  static Field field(IndexReader& reader, std::string_view name, IndexReader::FieldSegments info,
                     const TypedProximity& options, size_t index,
                     std::shared_ptr<const IndexReader::FrequentWords>& frequent) {
    const api::FieldProximity settings = options.fields.empty() ? api::FieldProximity{} : options.fields[index];
    auto* type = reader.schema()->getFieldTypePtr(name);
    if (settings.off || !type || type->type() != FieldType::TEXT || !type->hasPositions()
        || type->isPluginOutput() || !hasPositions(info)) return {};
    Field result;
    bool endpos = static_cast<const TextFieldType&>(*type).endpos;
    result.begun = settings.completions.value_or(endpos);
    int64_t values = info.exists() ? info.stats().docsWithField : 0;
    if (endpos) {
      // Shares written for this field need complete ends.
      frequent = settings.start || settings.whole ? reader.requireFrequentWords(name) : reader.findFrequentWords(name);
      if (frequent) {
        values = frequent->valueCount;
        result.frequent = frequent.get();
        result.ends = true;
        result.wholeShare = settings.whole.value_or(options.whole.value_or(0.25f));
        result.shares = {settings.start.value_or(options.start.value_or(0.25f)), result.wholeShare};
      }
    }
    auto tokens = info.exists() ? info.stats().sumTotalTermFreq : 0;
    result.factor = settings.factor.value_or(tokens > 0
        ? (float)std::min(1.0, std::sqrt(8.0 * (double)values / (double)tokens)) : 1.0f);
    return result;
  }

  template <class Edges>
  static void validateScoreRange(const ProximityPlan* plan, const Edges& edges, float multiplier, bool raisedWhole) {
    double text = 0.0;
    double positional = 0.0;
    for (const auto& edge : edges) {
      double best = 0.0;
      for (const auto& a : edge.alternatives) {
        double price = (double)a.weight * a.bm25.highestScore();
        float whole = a.wholeFactor(a.info != nullptr);
        text += whole > 0.0f ? (double)whole * price : price;
        if (plan) {
          const auto& field = plan->fields[(size_t)a.field];
          best = std::max(best, price * (double)field.factor * (double)field.shares.multiple.whole);
        }
      }
      positional += best;
    }
    double bonus = plan ? positional * (double)plan->weight : 0.0;
    constexpr double max = std::numeric_limits<float>::max();
    if (bonus > max || text + bonus > max || (text + bonus) * (double)multiplier > max) {
      if (raisedWhole) throw RequestError("The score bound exceeds the score range. Use a smaller factors.whole_word.");
      throw RequestError("proximity would exceed the score range");
    }
  }

  static TypedLayout::Word geometry(const TypoQuery& query, int32_t group, const Spellings::Edge& edge) {
    const auto& layout = *query.getLayout();
    const auto& words = query.getTyped().words;
    TypedLayout::Word result;
    // Prefer the geometry of the whole edge. Otherwise keep an empty slot in
    // its run even when this analyzer dropped that place.
    for (size_t w = 0; w < words.size(); ++w) {
      const auto& typed = words[w];
      if (typed.group != group || typed.first != edge.first || typed.places != edge.places) continue;
      const auto at = layout.words[w];
      if (at.origin == TypedLayout::Origin::ORIGINAL) return at;
      if (at.run >= 0) result = at;
    }
    if (result.run >= 0) return result;
    if (query.getTyped().synonyms && std::ranges::any_of(edge.spellings, [&](const Spelling& s) {
          return s.kind == Spelling::Kind::SYNONYM && s.group == group;
        })) {
      for (size_t w = 0; w < words.size(); ++w) {
        const auto& typed = words[w];
        const auto at = layout.words[w];
        if (typed.group != group || typed.first < edge.first || typed.end() > edge.end()
            || at.origin != TypedLayout::Origin::ORIGINAL || at.run < 0) continue;
        if (result.run < 0) result = {at.run, at.first, at.last, TypedLayout::Origin::SYNONYM};
        else if (result.run == at.run) {
          result.first = std::min(result.first, at.first);
          result.last = std::max(result.last, at.last);
        }
      }
      if (result.run >= 0) return result;
    }
    for (size_t r = 0; r < layout.runs.size(); ++r) {
      const auto& run = layout.runs[r];
      if (run.group == group && run.firstPlace <= edge.first && edge.end() <= run.endPlace) {
        return {(int32_t)r, 0, run.end > 0 ? run.end - 1 : 0, TypedLayout::Origin::EXCLUDED};
      }
    }
    return {};
  }

  enum class Exact : uint8_t { NONE, SPACING, ORIGINAL };

  static Exact exact(const TypoQuery& query, const Spellings::Edge& edge, const Spelling& spelling) {
    using Kind = Spelling::Kind;
    if (spelling.edits != 0 || spelling.kind == Kind::CORRECTION || spelling.kind == Kind::MARK
        || spelling.kind == Kind::SYNONYM) return Exact::NONE;
    const auto& typed = query.getTyped();
    const auto& layout = *query.getLayout();
    bool split = spelling.kind == Kind::SPLIT;
    bool join = false;
    bool space = true;
    for (size_t i = 0; i < typed.words.size(); ++i) {
      const auto& word = typed.words[i];
      if (word.group != spelling.group || word.first < edge.first) continue;
      auto origin = layout.words[i].origin;
      if (word.first != edge.first || word.places != edge.places) {
        // The boundaries between the source words disappear in a join.
        if (word.end() < edge.end() && origin == TypedLayout::Origin::ORIGINAL) {
          space &= typed.places[(size_t)word.end() - 1].next == TypedWords::Link::SPACE;
        }
        continue;
      }
      if (split) {
        std::string_view middle = spelling.inner.empty() ? std::string_view{} : spelling.inner.front();
        size_t rest = word.form.size() - std::min(word.form.size(), spelling.term.size() + spelling.second.size());
        if (origin == TypedLayout::Origin::ORIGINAL && rest == middle.size()
            && word.form.starts_with(spelling.term) && word.form.ends_with(spelling.second)
            && word.form.substr(spelling.term.size(), rest) == middle) return Exact::SPACING;
      } else if (word.form == spelling.term) {
        if (origin == TypedLayout::Origin::ORIGINAL) return Exact::ORIGINAL;
        join |= origin == TypedLayout::Origin::JOIN;
      }
    }
    return join && space ? Exact::SPACING : Exact::NONE;
  }
};
