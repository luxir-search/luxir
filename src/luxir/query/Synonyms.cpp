// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/Synonyms.h"

#include <format>
#include <utility>

#include <boost/container_hash/hash.hpp>

#include "luxir/util/ApiError.h"
#include "luxir/util/Cursor.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

Synonyms::Synonyms(std::vector<SynonymEntry> entries) : entries(std::move(entries)), hash(0) {
  if (this->entries.empty()) return;
  auto number = [&](auto value) { hash = Hash::hash(&value, sizeof(value), hash); };
  auto side = [&](std::string_view text, size_t entry) {
    Cursor cursor(text);
    cursor.skipWs();
    if (cursor.atEnd()) throw RequestError(std::format("Synonym entry {} has a blank side", entry));
    number((uint64_t)text.size());
    hash = Hash::hash(text.data(), text.size(), hash);
  };
  number((uint64_t)this->entries.size());
  for (size_t i = 0; i < this->entries.size(); ++i) {
    const SynonymEntry& entry = this->entries[i];
    if (entry.from.size() < (entry.to.empty() ? 2u : 1u)) {
      throw RequestError(std::format("Synonym entry {} needs {}", i + 1,
                                     entry.to.empty() ? "at least two equal sides" : "at least one source"));
    }
    if (!(entry.weight > 0.0 && entry.weight <= 1.0)) {
      throw RequestError(std::format("Synonym entry {} weight must be in (0, 1]", i + 1));
    }
    number((uint64_t)entry.from.size());
    number((uint64_t)entry.to.size());
    number(entry.weight);
    for (const auto& from : entry.from) side(from, i + 1);
    for (const auto& to : entry.to) side(to, i + 1);
  }
}

size_t Synonyms::Compiled::ArcHash::operator()(ArcView arc) const {
  size_t hash = arc.from;
  boost::hash_combine(hash, arc.gap);
  boost::hash_combine(hash, arc.form);
  return hash;
}

Synonyms::Compiled Synonyms::compile(std::function_ref<std::vector<Term>(std::string_view)> readSource) const {
  Compiled compiled;
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& entry = entries[i];
    for (size_t s = 0; s < entry.from.size(); ++s) {
      auto terms = readSource(entry.from[s]);
      if (terms.empty()) continue;
      size_t node = 0;
      int32_t previous = terms.front().position;
      for (auto& term : terms) {
        int32_t gap = term.position - previous;
        previous = term.position;
        auto [arc, added] = compiled.arcs.try_emplace(Compiled::Arc{node, gap, std::move(term.form)},
                                                       compiled.terminals.size());
        node = arc->second;
        if (added) compiled.terminals.emplace_back();
      }
      compiled.terminals[node].push_back({i, s});
    }
  }
  return compiled;
}

void Synonyms::Compiled::match(int32_t group, std::span<const Word> words, std::vector<SynonymMatch>& out) const {
  int32_t furthest = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    size_t node = 0;
    int32_t previous = words[i].position;
    const std::vector<Side>* longest = nullptr;
    int32_t end = furthest;
    for (size_t j = i; j < words.size(); ++j) {
      const Word& word = words[j];
      if (word.run != words[i].run || word.form.empty()) break;
      auto arc = arcs.find(ArcView{node, word.position - previous, word.form});
      if (arc == arcs.end()) break;
      node = arc->second;
      previous = word.position;
      if (word.end > furthest && !terminals[node].empty()) {
        longest = &terminals[node];
        end = word.end;
      }
    }
    // At this start only the longest survives. A match starting earlier
    // contains it if that match reaches at least to its end.
    if (longest) {
      for (const auto& side : *longest) out.push_back({group, words[i].first, end, side.entry, side.side});
      furthest = end;
    }
  }
}

} // namespace luxir
