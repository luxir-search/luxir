// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/Synonyms.h"

#include <algorithm>
#include <format>
#include <tuple>
#include <utility>

#include <boost/container_hash/hash.hpp>
#include <uni_algo/conv.h>
#include <uni_algo/prop.h>

#include "luxir/api/luxir_types.hpp"
#include "luxir/util/ApiError.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

SynonymSet::SynonymSet(std::vector<SynonymEntry> entries, size_t firstEntry) : entries(std::move(entries)), hash(0) {
  bytes = sizeof(*this) + this->entries.capacity() * sizeof(SynonymEntry);
  if (this->entries.empty()) return;
  auto number = [&](auto value) { hash = Hash::hash(&value, sizeof(value), hash); };
  auto side = [&](const std::string& text, size_t entry) {
    if (!una::is_valid_utf8(text)) throw RequestError(std::format("Synonym entry {} has invalid UTF-8", entry));
    if (std::ranges::none_of(una::utf8to32u(text), [](char32_t cp) {
          una::codepoint::prop p(cp);
          return !p.White_Space() && !p.General_Category_Cc() && !p.General_Category_Cf();
        })) throw RequestError(std::format("Synonym entry {} has a blank side", entry));
    bytes += text.capacity();
    number((uint64_t)text.size());
    hash = Hash::hash(text.data(), text.size(), hash);
  };
  number((uint64_t)this->entries.size());
  for (size_t i = 0; i < this->entries.size(); ++i) {
    const SynonymEntry& entry = this->entries[i];
    size_t ordinal = firstEntry + i + 1;
    if (entry.from.size() < (entry.to.empty() ? 2u : 1u)) {
      throw RequestError(std::format("Synonym entry {} needs {}", ordinal,
                                     entry.to.empty() ? "at least two equal sides" : "at least one source"));
    }
    if (!(entry.weight > 0.0 && entry.weight <= 1.0)) {
      throw RequestError(std::format("Synonym entry {} weight must be in (0, 1]", ordinal));
    }
    number((uint64_t)entry.from.size());
    number((uint64_t)entry.to.size());
    number(entry.weight);
    bytes += (entry.from.capacity() + entry.to.capacity()) * sizeof(std::string);
    for (const auto& from : entry.from) side(from, ordinal);
    for (const auto& to : entry.to) side(to, ordinal);
  }
}

SynonymEntry SynonymSet::readEntry(const api::SynonymEntry& entry, size_t ordinal) {
  auto sides = [](std::span<const std::string_view> input) {
    return std::vector<std::string>(input.begin(), input.end());
  };
  if (const auto* named = std::get_if<std::string_view>(&entry.kind)) {
    throw RequestError(std::format("Synonym entry {} names set '{}'", ordinal, *named));
  }
  if (const auto* equal = std::get_if<api::ArrStr>(&entry.kind)) return {sides(equal->v)};
  if (const auto* rule = std::get_if<api::SynonymRule>(&entry.kind); rule && !rule->to.empty()) {
    return {sides(rule->from), sides(rule->to), rule->weight.value_or(1.0)};
  }
  throw RequestError(std::format("Synonym entry {} needs a target", ordinal));
}

void SynonymSet::account(const std::shared_ptr<StorageMemory>& memory) const {
  std::lock_guard lock(mutex);
  if (!charge.charged()) charge = StorageCharge(memory, bytes);
}

size_t SynonymSet::Compiled::estimatedBytes() const {
  size_t bytes = arcs.bucket_count() * sizeof(decltype(arcs)::value_type)
      + terminals.capacity() * sizeof(decltype(terminals)::value_type);
  for (const auto& [arc, _] : arcs) bytes += arc.form.capacity();
  for (const auto& terminal : terminals) bytes += terminal.capacity() * sizeof(Side);
  return bytes;
}

const SynonymSet::Compiled& SynonymSet::source(Analysis analysis, Read readSource) const {
  std::lock_guard lock(mutex);
  if (auto found = sources.find(analysis); found != sources.end()) return found->second;
  auto it = sources.emplace(analysis, compile(readSource)).first;
  auto added = sizeof(*it) + 3 * sizeof(void*) + it->second.estimatedBytes();
  try {
    charge.grow(added);
  } catch (...) {
    sources.erase(it);
    throw;
  }
  bytes += added;
  return it->second;
}

std::span<const SynonymSet::Term> SynonymSet::target(Analysis analysis, const std::string& side, Read readTarget) const {
  std::lock_guard lock(mutex);
  auto key = std::pair(analysis, std::string_view(side));
  if (auto found = targets.find(key); found != targets.end()) return found->second;
  auto it = targets.emplace(key, readTarget(side)).first;
  auto added = sizeof(*it) + 3 * sizeof(void*) + it->second.capacity() * sizeof(Term);
  for (const auto& term : it->second) added += term.form.capacity();
  try {
    charge.grow(added);
  } catch (...) {
    targets.erase(it);
    throw;
  }
  bytes += added;
  return it->second;
}

size_t SynonymSet::Compiled::ArcHash::operator()(ArcView arc) const {
  size_t hash = arc.from;
  boost::hash_combine(hash, arc.gap);
  boost::hash_combine(hash, arc.form);
  return hash;
}

SynonymSet::Compiled SynonymSet::compile(Read readSource) const {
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

void SynonymSet::Compiled::match(int32_t group, std::span<const Word> words,
                               std::vector<SynonymMatch>& out, size_t part) const {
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
      for (const auto& side : *longest) out.push_back({group, words[i].first, end, side.entry, side.side, part});
      furthest = end;
    }
  }
}

static std::vector<Synonyms::Part> onePart(std::vector<SynonymEntry> entries) {
  std::vector<Synonyms::Part> parts;
  if (!entries.empty()) parts.push_back({.set = std::make_shared<SynonymSet>(std::move(entries))});
  return parts;
}

Synonyms::Synonyms(std::vector<SynonymEntry> entries) : Synonyms(onePart(std::move(entries))) {}

Synonyms::Synonyms(std::vector<Part> parts) : parts(std::move(parts)) {
  for (const auto& part : this->parts) {
    auto id = part.set->identity();
    hash = Hash::hash(&id, sizeof(id), hash);
  }
}

void Synonyms::match(SynonymSet::Analysis analysis, SynonymSet::Read readSource, int32_t group,
                     std::span<const Word> words, std::vector<SynonymMatch>& out) const {
  size_t first = out.size();
  for (size_t p = 0; p < parts.size(); ++p) {
    if (!parts[p].set->getEntries().empty()) parts[p].set->source(analysis, readSource).match(group, words, out, p);
  }
  if (parts.size() <= 1) return;
  auto found = std::span(out).subspan(first);
  std::ranges::sort(found, {}, [](const SynonymMatch& match) {
    return std::tuple(match.first, -match.end, match.part, match.entry, match.side);
  });
  // A part already removed its own contained sources. A source hidden this
  // way is also hidden by anything that contains the longer source.
  int32_t start = -1, end = 0;
  for (auto match : found) {
    if (match.end > end) {
      start = match.first;
      end = match.end;
    }
    if (match.first == start && match.end == end) out[first++] = match;
  }
  out.resize(first);
}

} // namespace luxir
