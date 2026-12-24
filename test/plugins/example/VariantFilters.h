// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "luxir/analysis/Analyzer.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/plugin/Registries.h"

// Small filters for the DerivedTerms contract: leading grams, word pairs, and
// one that stacks a second token at a position.
namespace luxir::example {

inline int32_t sizeParam(const api::AnalyzerComponent& def, std::string_view name, int32_t fallback) {
  for (const auto& [key, value] : def.params) {
    if (key != name) continue;
    if (auto* number = std::get_if<int64_t>(&value->kind)) return (int32_t) *number;
    throw std::invalid_argument(std::string(name) + " must be an integer");
  }
  return fallback;
}

class PrefixesFilter : public TokenFilter {
  int32_t minGram, maxGram;
  std::string word;
  size_t end = 0;
  int32_t length = 0;
  int increment = 0;

public:
  PrefixesFilter(std::unique_ptr<TokenStream> source, int32_t minGram, int32_t maxGram)
      : TokenFilter(std::move(source)), minGram(minGram), maxGram(maxGram) {}

  void reset() override {
    TokenFilter::reset();
    word.clear();
    end = 0;
    increment = 0;
  }

  bool incrementToken() override {
    for (;;) {
      if (end == word.size() || length == maxGram) {
        if (!source().incrementToken()) return false;
        word.assign(token.text);
        end = 0;
        length = 0;
        increment += token.positionIncrement;
      }
      while (end < word.size() && length < maxGram) {
        size_t bytes = 1;  // a malformed byte stands alone
        while (bytes < 4 && codePointCount(std::string_view(word).substr(end, bytes)) != 1) bytes++;
        if (codePointCount(std::string_view(word).substr(end, bytes)) != 1) bytes = 1;
        end += bytes;
        if (++length < minGram) continue;
        token.text = std::string_view(word).substr(0, end);
        token.positionIncrement = std::exchange(increment, 0);
        return true;
      }
    }
  }
};

// Joins each token with the next one, "_" standing in for a hole.
class PairsFilter : public TokenFilter {
  std::string separator;
  std::string current, next, pair;
  bool primed = false;
  int holes = 0;

  bool advance() {
    if (holes > 0) {
      current = --holes > 0 ? "_" : next;
      return true;
    }
    if (!source().incrementToken()) return false;
    holes = token.positionIncrement - 1;
    next.assign(token.text);
    current = holes > 0 ? "_" : next;
    return true;
  }

public:
  PairsFilter(std::unique_ptr<TokenStream> source, std::string separator)
      : TokenFilter(std::move(source)), separator(std::move(separator)) {}

  void reset() override {
    TokenFilter::reset();
    primed = false;
    holes = 0;
  }

  bool incrementToken() override {
    if (!primed && !advance()) return false;
    primed = true;
    pair = current + separator;
    if (!advance()) return false;
    pair += current;
    token.text = pair;
    token.positionIncrement = 1;
    return true;
  }
};

// Follows every "b" with "b2" at the same position.
class StackFilter : public TokenFilter {
  bool pending = false;

public:
  explicit StackFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  void reset() override {
    TokenFilter::reset();
    pending = false;
  }

  bool incrementToken() override {
    if (pending) {
      pending = false;
      token.text = "b2";
      token.positionIncrement = 0;
      return true;
    }
    if (!source().incrementToken()) return false;
    pending = token.text == "b";
    return true;
  }
};

inline void registerVariantFilters(Registries& r) {
  r.analysis.addFilter("example_prefixes", [](const api::AnalyzerComponent& def) {
    struct Factory : TokenFilterFactory {
      std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
        return std::make_unique<PrefixesFilter>(std::move(source), derived.minGram, derived.maxGram);
      }
    };
    auto factory = std::make_unique<Factory>();
    factory->name = "example_prefixes";
    factory->stateful = true;
    factory->derived.kind = DerivedTerms::Kind::PREFIXES;
    factory->derived.minGram = sizeParam(def, "min", 2);
    factory->derived.maxGram = sizeParam(def, "max", 3);
    return std::unique_ptr<TokenFilterFactory>(std::move(factory));
  });
  r.analysis.addFilter("example_pairs", [](const api::AnalyzerComponent&) {
    struct Factory : TokenFilterFactory {
      std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
        return std::make_unique<PairsFilter>(std::move(source), derived.separator);
      }
    };
    auto factory = std::make_unique<Factory>();
    factory->name = "example_pairs";
    factory->stateful = true;
    factory->derived.kind = DerivedTerms::Kind::PAIRS;
    factory->derived.separator = "+";
    factory->derived.filler = "_";
    return std::unique_ptr<TokenFilterFactory>(std::move(factory));
  });
  r.analysis.addFilter("example_stack", [](const api::AnalyzerComponent&) {
    struct Factory : TokenFilterFactory {
      std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
        return std::make_unique<StackFilter>(std::move(source));
      }
    };
    auto factory = std::make_unique<Factory>();
    factory->name = "example_stack";
    factory->stateful = true;
    return std::unique_ptr<TokenFilterFactory>(std::move(factory));
  });
}

}  // namespace luxir::example
