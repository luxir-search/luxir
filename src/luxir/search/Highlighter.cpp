// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/Highlighter.h"

#include <deque>
#include <ranges>
#include <boost/container/small_vector.hpp>

#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/api/build.h"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/ListPhraseMatcher.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/search/Collector.h"
#include "luxir/search/HighlightFragments.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/SearchOverrides.h"

namespace luxir {
namespace {
using namespace highlight;

bool isText(FieldType* type) {
  return type && type->type() == FieldType::TEXT && !type->isPluginOutput();
}

bool isStoredText(const FieldType* type) {
  return type && type->hasStoredPhraseSource() && !flattenedType(type) && !type->isPluginOutput();
}

struct Phrase {
  std::vector<std::vector<std::string_view>> slots;
  std::vector<int32_t> positions;
  int32_t slop;
  PhraseAnchors anchors;
  bool operator==(const Phrase&) const = default;
};

struct Term {
  boost::container::small_vector<const CachedTermInfo*, 1> infos;  // Distinct bound facts from the sources.
  uint32_t unit = UINT32_MAX;
  bool phrase = false;
};

struct Pattern {
  const TermPredicate& predicate;
  const Query& query;
  uint32_t unit;
};

struct Variant {
  const TextFieldType* type;
  std::string_view physical;
  uint32_t& units;  // The next unit in the logical field.
  boost::unordered_flat_map<std::string_view, Term, PackedTermHash, PackedTermEqual> terms;
  std::vector<Pattern> patterns;
  std::vector<std::pair<Phrase, uint32_t>> phrases;
  bool hasAnchors = false;

  Variant(const TextFieldType* type, std::string_view physical, uint32_t& units)
      : type(type), physical(physical), units(units) {}
};

struct Field {
  std::string input, output;
  std::map<std::string_view, Variant, std::less<>> variants;
  HighlightPath path = HighlightPath::INELIGIBLE;
  std::string checkpoint;
  size_t checkpointInput = SIZE_MAX;
  uint32_t units = 0;

  Field(std::string_view input, std::string_view output) : input(input), output(output) {}
};

struct FieldMatches {
  std::pmr::vector<Match> matches;
  std::pmr::vector<Mark> marks;
  std::pmr::vector<size_t> frequencies;

  explicit FieldMatches(std::pmr::memory_resource& mr) : matches(&mr), marks(&mr), frequencies(&mr) {}

  void clear(size_t units) {
    matches.clear();
    marks.clear();
    frequencies.assign(units, 0);
  }
};

constexpr Bytes missingBytes{UINT32_MAX, 0};

struct TokenSpan {
  int32_t position;
  uint32_t value;
  Bytes bytes;  // Postings start with missingBytes until the bucket is read.
  std::vector<int32_t>* list;  // Shared phrase position list, if any.
  const Term* term;
  bool marked = false;
};

struct RowHits {
  std::string_view entry;
  std::pmr::vector<TokenSpan> tokens;

  explicit RowHits(std::pmr::memory_resource& mr) : tokens(&mr) {}
};

Bytes sourceBytes(std::string_view text, int begin, int end) {
  if (begin < 0 || begin >= end || (size_t)end > text.size() ||
      ((uint8_t)text[begin] & 0xc0) == 0x80 ||
      ((size_t)end < text.size() && ((uint8_t)text[end] & 0xc0) == 0x80)) return {};
  return {(uint32_t)begin, (uint32_t)end};
}

// Analyze each touched bucket once. The query's terms in it, in order, are its
// hits. Check all of them, including terms with no posting in this document.
class BucketAnalysis {
  const Variant& variant;
  const PositionCheckpoints& checkpoints;
  std::span<const std::string_view> values;
  std::span<TokenSpan> hits;
  FieldTokenStream stream;
  RequestMemTracker& memory;
  WorkCheck work;

  size_t endHit(size_t first, int32_t position) const {
    return (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)hits.size(), position,
        [&](int64_t i) { return hits[(size_t)i].position; });
  }

  void read(PositionCheckpoints::Bucket bucket, size_t first, size_t end) {
    if (hits[first].bytes != missingBytes) return;
    if (highlightPathStats) highlightPathStats->buckets.fetch_add(1, std::memory_order_relaxed);
    size_t estimate = 2ull * (bucket.endOffset - bucket.startOffset);
    memory.charge(estimate, "highlight", "highlight analysis");
    auto release = scope_guard([&] { memory.release(estimate); });
    stream.seek(bucket);
    PackedTerm::TermBuffer scratch;
    for (; stream.next(); work.tick()) {
      auto text = PackedTerm::fitTerm(variant.type->longTerms, stream.token().text, scratch);
      if (!text) throw HighlightPath::MISMATCH;
      auto term = variant.terms.find(*text);
      if (term == variant.terms.end()) continue;
      if (first == end || hits[first].term != &term->second) throw HighlightPath::MISMATCH;
      auto bytes = sourceBytes(values[bucket.value], stream.startOffset, stream.endOffset);
      if (bytes.start == bytes.end) throw HighlightPath::MISMATCH;
      hits[first++].bytes = bytes;
    }
    if (first != end) throw HighlightPath::MISMATCH;
  }

  Bytes at(uint32_t position) {
    auto hit = std::ranges::lower_bound(hits, (int32_t)position, {}, &TokenSpan::position);
    assert(hit != hits.end() && hit->position == (int32_t)position);
    if (hit->bytes == missingBytes) {
      auto bucket = *checkpoints.bucketAt(hit->position);
      auto first = (size_t)(std::ranges::lower_bound(hits, bucket.start, {}, &TokenSpan::position) - hits.begin());
      read(bucket, first, endHit(first, bucket.end));
    }
    return hit->bytes;
  }

public:
  BucketAnalysis(const Variant& variant, TokenChain& chain, const PositionCheckpoints& checkpoints,
                 std::span<const std::string_view> values, std::span<TokenSpan> hits, SearchRequest& req)
      : variant(variant), checkpoints(checkpoints), values(values), hits(hits), stream(chain, values),
        memory(req.memoryTracker), work(req.control) {}

  void resolve(Match& match) {
    if (match.core == missingBytes) match.core = {at(match.first).start, at(match.last).end};
  }

  void marks(std::span<const Fragment> fragments, std::pmr::vector<Mark>& out) {
    for (size_t first = 0; first < hits.size() && !fragments.empty();) {
      work.tick();
      auto bucket = *checkpoints.bucketAt(hits[first].position);
      auto end = endHit(first, bucket.end);
      while (!fragments.empty() && (fragments.front().value < bucket.value ||
             (fragments.front().value == bucket.value && fragments.front().bytes.end <= bucket.startOffset))) {
        fragments = fragments.subspan(1);
      }
      auto group = hits.subspan(first, end - first);
      if (!fragments.empty() && fragments.front().value == bucket.value &&
          fragments.front().bytes.start < bucket.endOffset && std::ranges::any_of(group, &TokenSpan::marked)) {
        read(bucket, first, end);
        for (const auto& hit : group) if (hit.marked) out.push_back({hit.value, hit.bytes});
      }
      first = end;
    }
  }
};

class VariantWalk {
  const Variant& variant;
  std::unique_ptr<TokenChain> chain;
  PhrasePositionLists lists;
  std::pmr::deque<ListPhraseMatcher> matchers;
  std::pmr::vector<TokenSpan> tokens;
  std::pmr::vector<size_t> cursors;  // Forward token cursor per slot.
  std::pmr::vector<size_t> pieces;   // Match index per value of the current phrase witness.
  using ValueSpan = std::pair<int32_t, int32_t>;
  RequestControl& control;
  WorkCheck work;

  void reportPhrases(std::span<TokenSpan> hits, FieldMatches& out, bool byteAxis, size_t valueCount,
                     std::function_ref<std::optional<ValueSpan>(uint32_t)> spanOf) {
    if (hits.empty() || matchers.empty()) return;
    for (auto& token : hits) {
      work.tick();
      if (!token.list) continue;
      auto& list = *token.list;
      if (list.empty() || list.back() != token.position) list.push_back(token.position);
    }
    pieces.resize(valueCount, SIZE_MAX);
    for (auto [matcher, entry] : std::views::zip(matchers, variant.phrases)) {
      control.check();
      const auto& [phrase, unit] = entry;
      cursors.assign(phrase.slots.size(), 0);
      auto report = [&](std::span<const int32_t> positions, int32_t) {
        work.tick();
        size_t firstPiece = out.matches.size();
        for (size_t slot = 0; slot < positions.size(); ++slot) {
          work.tick();
          auto pos = positions[slot];
          auto& cursor = cursors[slot];
          assert(cursor < hits.size() && hits[cursor].position <= pos);
          cursor = (size_t)screaming::gallopLowerBound((int64_t)cursor, (int64_t)hits.size(),
              pos, [&](int64_t i) { return hits[(size_t)i].position; });
          for (auto& [position, value, bytes, list, term, marked] : hits.subspan(cursor)) {
            work.tick();
            if (position != pos) break;
            if (!list || bytes.start == bytes.end || !matcher.takesTerm(slot, list)) continue;
            auto coord = byteAxis ? bytes.start : (uint32_t)position;
            auto& piece = pieces[value];
            if (piece == SIZE_MAX) {
              piece = out.matches.size();
              out.matches.push_back({value, unit, coord, coord, bytes});
            } else {
              auto& match = out.matches[piece];
              match.first = std::min(match.first, coord);
              match.last = std::max(match.last, coord);
              match.core.start = std::min(match.core.start, bytes.start);
              match.core.end = std::max(match.core.end, bytes.end);
            }
            if (!marked && bytes != missingBytes) out.marks.push_back({value, bytes});
            marked = true;
          }
        }
        ++out.frequencies[unit];
        for (size_t i = firstPiece; i < out.matches.size(); ++i) {
          work.tick();
          pieces[out.matches[i].value] = SIZE_MAX;
        }
      };
      if (!phrase.anchors.any()) {
        matcher.forEachMatch(report);
      } else {
        uint32_t previous = UINT32_MAX;
        for (const auto& hit : hits) {
          work.tick();
          if (hit.value == previous) continue;
          previous = hit.value;
          if (auto span = spanOf(hit.value)) matcher.forEachMatch(report, span->first, span->second);
        }
      }
    }
    for (auto& token : hits) {
      work.tick();
      if (token.list) token.list->clear();
    }
  }

public:
  VariantWalk(const Variant& variant, std::pmr::memory_resource& mr, RequestControl& control)
      : variant(variant), chain(variant.type->analyzer_->createChain()), matchers(&mr),
        tokens(&mr), cursors(&mr), pieces(&mr), control(control), work(control) {
    std::pmr::vector<std::span<const std::string_view>> slots(&mr);
    for (const auto& [phrase, unit] : variant.phrases) {
      slots.clear();
      for (const auto& slot : phrase.slots) slots.emplace_back(slot);
      matchers.emplace_back(lists, slots, phrase.positions, phrase.slop, phrase.anchors);
    }
  }

  void analyze(std::span<const std::string_view> values, bool byteAxis, FieldMatches& out) {
    TextTokenWalk walk;
    std::pmr::vector<std::optional<ValueSpan>> spans(tokens.get_allocator().resource());
    if (variant.hasAnchors) spans.resize(values.size());
    bool positionsValid = true;
    auto spanOf = [&](uint32_t value) { return spans[value]; };
    for (uint32_t value = 0; value < values.size(); ++value) {
      control.check();
      size_t first = out.matches.size(), firstToken = tokens.size();
      try {
        auto span = walk.value(*chain, values[value], variant.type->longTerms, variant.physical,
                   [&](std::string_view text, int32_t position) {
          work.tick();
          auto term = variant.terms.find(text);
          std::optional<Bytes> bytes;
          auto offsets = [&] {
            if (!bytes) {
              auto& tok = chain->getToken();
              bytes = sourceBytes(values[value], chain->sourceOffset(tok.startOffset, false),
                                  chain->sourceOffset(tok.endOffset, true));
            }
            return *bytes;
          };
          auto record = [&](uint32_t unit) {
            auto span = offsets();
            if (span.start == span.end) return;
            auto coord = byteAxis ? span.start : (uint32_t)position;
            out.matches.push_back({value, unit, coord, coord, span});
          };
          if (term != variant.terms.end()) {
            if (term->second.phrase) tokens.push_back({position, value, offsets(), lists.find(text), &term->second});
            if (term->second.unit != UINT32_MAX) record(term->second.unit);
          }
          for (const auto& [predicate, query, unit] : variant.patterns) {
            work.tick();
            if (predicate.accepts(text)) record(unit);
          }
        });
        if (variant.hasAnchors && positionsValid && span.end < PostingsReader::END) {
          spans[value] = ValueSpan{(int32_t)span.start, (int32_t)span.end};
        }
        for (const auto& match : std::span(out.matches).subspan(first)) {
          work.tick();
          ++out.frequencies[match.unit];
          Mark mark{value, match.core};
          if (out.marks.empty() || out.marks.back() != mark) out.marks.push_back(mark);
        }
        continue;
      } catch (const DocumentError&) {
        out.matches.resize(first);
        tokens.resize(firstToken);
      }
      reportPhrases(tokens, out, byteAxis, values.size(), spanOf);
      tokens.clear();
      walk = TextTokenWalk();
      positionsValid = false;
    }
    reportPhrases(tokens, out, byteAxis, values.size(), spanOf);
    tokens.clear();
    control.check();
  }

  HighlightPath collect(std::span<const segdoc> docs, std::span<const uint32_t> rows, std::span<RowHits> result) {
    auto segment = (size_t)docs[rows.front()].segment();
    for (const auto& [text, term] : variant.terms) {
      control.check();
      std::optional<const TermsEnum::PostingsState*> state;
      for (auto* info : term.infos) if ((state = info->boundPostings(segment))) break;
      // A cached phrase can leave its original words unbound after using pairs.
      // Analyze the returned rows to avoid fetching the full word lists.
      if (!state) return HighlightPath::UNBOUND;
      if (!*state) continue;
      if (!(*state)->hasPositions) return HighlightPath::NO_POSITIONS;
      auto* list = term.phrase ? lists.find(text) : nullptr;
      DocsPosEnum postings(**state);
      PosEnum positions(postings);
      for (size_t i = 0; i < rows.size(); ++i) {
        work.tick();
        if (result[i].entry.empty()) continue;
        int32_t doc = docs[rows[i]].docId();
        if (postings.docId() < doc) postings.advance(doc);
        if (postings.docId() != doc) continue;
        // Ranked rows can contain the same document more than once.
        if (i && docs[rows[i - 1]].docId() == doc && !result[i - 1].entry.empty()) {
          for (auto hit : std::views::reverse(result[i - 1].tokens)) {
            work.tick();
            if (hit.term != &term) break;
            result[i].tokens.push_back(hit);
          }
          continue;
        }
        positions.startPositions();
        for (int32_t pos; (pos = positions.nextPosition()) != PosEnum::END;) {
          work.tick();
          result[i].tokens.push_back({pos, 0, missingBytes, list, &term});
        }
      }
    }
    return HighlightPath::POSTINGS;
  }

  std::pmr::vector<Fragment> fromPostings(RowHits& row, std::span<const std::string_view> values,
      FieldMatches& out, uint32_t width, const Options& options, SearchRequest& req, std::pmr::memory_resource& mr) {
    if (row.tokens.empty()) return std::pmr::vector<Fragment>(&mr);
    auto opened = PositionCheckpoints::open(row.entry, values, mr);
    if (!opened) throw HighlightPath::MISMATCH;
    const auto& checkpoints = *opened;
    std::ranges::sort(row.tokens, [&](const auto& a, const auto& b) {
      work.tick();
      return a.position < b.position;
    });
    for (auto& hit : row.tokens) {
      work.tick();
      auto value = checkpoints.valueAt(hit.position);
      if (!value) throw HighlightPath::GAP;
      hit.value = *value;
      if (hit.term->unit != UINT32_MAX) {
        auto pos = (uint32_t)hit.position;
        out.matches.push_back({hit.value, hit.term->unit, pos, pos, missingBytes});
        ++out.frequencies[hit.term->unit];
        hit.marked = true;
      }
    }
    auto spanOf = [&](uint32_t value) -> std::optional<ValueSpan> { return checkpoints.valueSpan(value); };
    reportPhrases(row.tokens, out, false, values.size(), spanOf);
    BucketAnalysis analysis(variant, *chain, checkpoints, values, row.tokens, req);
    auto resolve = [&](Match& match) { analysis.resolve(match); };
    auto fragments = select(values, out.matches, out.frequencies, width, options, control, mr,
                            std::function_ref<void(Match&)>(resolve));
    analysis.marks(fragments, out.marks);
    return fragments;
  }

};

class Highlighter final : public HitDecorator, private QueryVisitor {
  SearchRequest& req;
  IndexReader* reader = nullptr;
  const Query* overrideQuery;
  std::string path;
  Options options;
  std::map<std::string, Field, std::less<>> fields;
  bool explicitFields;
  std::vector<std::string_view> inputs;
  std::vector<Field*> active;

  Variant* target(std::string_view physical) {
    req.control.check();
    auto* type = req.schema->physical(physical);
    if (!isText(type) || isGeneratedField(physical)) return {};
    auto root = physical.substr(0, labelSplit(physical));
    if (spaceParentPath(root) != path || !isStoredText(req.schema->physical(root))) return {};
    auto it = fields.find(root);
    if (it == fields.end()) {
      if (explicitFields) return {};
      auto local = root.substr(path.empty() ? 0 : path.size() + 1);
      it = fields.try_emplace(std::string(root), local, local).first;
    }
    auto& field = it->second;
    return &field.variants.try_emplace(physical, static_cast<const TextFieldType*>(type),
                                      physical, field.units).first->second;
  }

  void term(std::string_view name, std::string_view text, float) override {
    if (auto t = target(name)) {
      auto& term = t->terms[text];
      if (term.unit == UINT32_MAX) term.unit = t->units++;
    }
  }

  void markedPhrase(std::string_view name, std::span<const std::span<const std::string_view>> slots,
                    std::span<const int32_t> positions, int32_t slop, PhraseAnchors anchors, float) override {
    addPhrase(name, slots, positions, slop, anchors);
  }

  void phrase(std::string_view name, std::span<const std::span<const std::string_view>> slots,
              std::span<const int32_t> positions, int32_t slop, float) override {
    addPhrase(name, slots, positions, slop, {});
  }

  void addPhrase(std::string_view name, std::span<const std::span<const std::string_view>> slots,
                 std::span<const int32_t> positions, int32_t slop, PhraseAnchors anchors) {
    if (slots.empty()) return;
    if (auto t = target(name)) {
      Phrase phrase{{}, {positions.begin(), positions.end()}, slop, anchors};
      for (auto slot : slots) {
        auto& terms = phrase.slots.emplace_back(slot.begin(), slot.end());
        std::ranges::sort(terms);
        terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
        for (auto text : terms) t->terms[text].phrase = true;
      }
      if (!std::ranges::contains(t->phrases, phrase, [](const auto& p) -> const Phrase& { return p.first; })) {
        t->phrases.emplace_back(std::move(phrase), t->units++);
        t->hasAnchors |= anchors.any();
      }
    }
  }

  void pattern(std::string_view name, const TermPredicate& predicate, float, const Query& query) override {
    if (auto t = target(name)) {
      if (!std::ranges::any_of(t->patterns, [&](const auto& p) { return query.equals(p.query); })) {
        t->patterns.push_back({predicate, query, t->units++});
      }
    }
  }

  void bindPostings(Field& field, std::span<const QuerySource> sources) {
    if (!options.maxFragments || field.variants.size() != 1) return;
    auto& variant = field.variants.begin()->second;
    if (!variant.patterns.empty() || !variant.type->analyzer_->tokenLocal) return;
    field.path = HighlightPath::UNBOUND;
    for (auto& [text, term] : variant.terms) {
      req.control.check();
      for (const auto& source : sources) {
        auto* info = source.context.boundTerm(variant.physical, text);
        if (info && !std::ranges::contains(term.infos, info)) term.infos.push_back(info);
      }
      if (term.infos.empty()) return;
    }
    field.path = HighlightPath::POSTINGS;
    field.checkpoint = PositionCheckpoints::storedName(variant.physical.substr(path.empty() ? 0 : path.size() + 1));
    field.checkpointInput = inputs.size();
    inputs.push_back(field.checkpoint);
  }

public:
  Highlighter(SearchRequest& req, FieldResolver& resolver, const api::Highlight& spec, const Query* overrideQuery)
      : req(req), overrideQuery(overrideQuery), path(resolver.path()), explicitFields(!spec.fields.empty()) {
    options.maxFragments = spec.max_fragments.value_or(3);
    options.size = spec.fragment_size.value_or(150);
    using Format = api::Highlight::Format;
    if (options.maxFragments < 0 || options.maxFragments > 100)
      throw RequestError("highlight.max_fragments must be between 0 and 100");
    if (options.size < 1 || options.size > 65536)
      throw RequestError("highlight.fragment_size must be between 1 and 65536");
    auto format = spec.format.value_or(Format::TAGGED);
    if (format != Format::TAGGED && format != Format::PARTS)
      throw RequestError("unknown highlight.format");
    options.parts = format == Format::PARTS;
    if (options.parts && (spec.pre_tag || spec.post_tag || spec.escape_html))
      throw RequestError("highlight.format PARTS does not accept pre_tag, post_tag or escape_html");
    options.preTag = spec.pre_tag.value_or(options.preTag);
    options.postTag = spec.post_tag.value_or(options.postTag);
    options.escape = spec.escape_html.value_or(true);
    for (auto name : spec.fields) {
      try {
        if (name.find_first_of("*?") != std::string_view::npos) throw RequestError("expected a field name");
        const auto& found = resolver.resolveLocal(name, OpClass::RETRIEVE);
        auto root = found.logicalName;
        auto* primary = req.schema->physical(root);
        if (found.fieldType->isPluginOutput() || !isStoredText(primary) ||
            !(isText(primary) || (found.owner && std::ranges::any_of(found.owner->variants, [](const auto& v) {
              return isText(v.second.get());
            })))) {
          throw RequestError("expected a stored field with a TEXT representation");
        }
        auto local = std::string_view(root).substr(path.empty() ? 0 : path.size() + 1);
        if (!fields.try_emplace(root, local, name).second) throw RequestError("duplicate logical field");
      } catch (const RequestError& error) {
        throw RequestError(std::format("highlight.fields '{}': {}", name, error.what()), "invalid_field");
      }
    }
  }

  std::string_view columnName() const override { return "_highlight_"; }

  void bind(std::span<const QuerySource> sources) override {
    if (sources.empty()) return;
    reader = &sources.front().context.topReader;
    if (overrideQuery) overrideQuery->visit(*this, sources.front().context);
    else for (const auto& [query, context] : sources) if (query) query->visit(*this, context);
    for (auto& [root, field] : fields) {
      if (!field.units) continue;
      inputs.push_back(field.input);
      active.push_back(&field);
    }
    for (auto* field : active) bindPostings(*field, sources);
  }

  std::span<const std::string_view> storedInputs() const override { return inputs; }

  void decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows, StoredValues stored,
                std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
    if (active.empty() || rows.empty()) return;
    RequestMemResource tracking(req.memoryTracker, "highlight scratch", "highlight");
    std::pmr::unsynchronized_pool_resource scratch(&tracking);
    FieldMatches matches(scratch);
    for (size_t input = 0; input < active.size(); ++input) {
      const auto& field = *active[input];
      std::pmr::deque<VariantWalk> variants(&scratch);
      for (const auto& [physical, variant] : field.variants) variants.emplace_back(variant, scratch, req.control);
      bool byteAxis = variants.size() > 1;
      uint32_t window = (uint32_t)(byteAxis ? options.size : std::max(1, options.size / 6));
      auto path = disableHighlightPostings ? HighlightPath::INELIGIBLE : field.path;
      std::pmr::vector<RowHits> hits(&scratch);
      if (path == HighlightPath::POSTINGS) {
        const auto& variant = field.variants.begin()->second;
        auto seg = (size_t)docs[rows.front()].segment();
        auto* postings = reader->segments()[seg].segmentCore().spaceReader(this->path);
        const auto* record = postings ? postings->fieldInfo(variant.physical) : nullptr;
        if (record && !variant.type->matchesAnalysisFingerprint(record->analysisFingerprint()))
          path = HighlightPath::MISMATCH;
      }
      if (path == HighlightPath::POSTINGS) {
        hits.reserve(rows.size());
        for (auto row : rows) {
          auto entries = stored(field.checkpointInput, row);
          auto& hit = hits.emplace_back(scratch);
          if (!entries.empty()) hit.entry = entries.front();
        }
        path = variants.front().collect(docs, rows, hits);
      }
      for (size_t i = 0; i < rows.size(); ++i) {
        auto row = rows[i];
        auto values = stored(input, row);
        if (values.empty()) continue;
        matches.clear(field.units);
        std::pmr::vector<Fragment> fragments(&scratch);
        auto route = path;
        if (route == HighlightPath::POSTINGS) {
          if (hits[i].entry.empty()) route = HighlightPath::NO_ENTRY;
          else try {
            fragments = variants.front().fromPostings(hits[i], values, matches, window, options, req, scratch);
          } catch (HighlightPath failed) {
            route = failed;
            matches.clear(field.units);
          }
        }
        if (route != HighlightPath::POSTINGS) {
          size_t largest = 0;
          for (auto value : values) {
            largest = std::max(largest, value.size());
            req.control.check();
          }
          {
            size_t estimate;
            if (__builtin_mul_overflow(largest, 2 * variants.size(), &estimate))
              req.memoryTracker.chargeOverflow("highlight", "highlight analysis");
            req.memoryTracker.charge(estimate, "highlight", "highlight analysis");
            auto release = scope_guard([&] { req.memoryTracker.release(estimate); });
            for (auto& variant : variants) variant.analyze(values, byteAxis, matches);
          }
          fragments = select(values, matches.matches, matches.frequencies, window, options, req.control, scratch);
        }
        if (highlightPathStats) highlightPathStats->rows[(size_t)route].fetch_add(1, std::memory_order_relaxed);
        if (fragments.empty()) continue;
        auto result = render(values, fragments, matches.marks, options, req.control, scratch, mr);
        if (out[row].isNull()) out[row].kind.emplace<api::Map>();
        auto& map = std::get<api::Map>(out[row].kind).fields;
        *api::build::mapSlot(map, active.size(), api::build::arenaStr(mr, field.output), mr) = result;
      }
    }
  }
};
} // namespace

std::shared_ptr<HitDecorator> makeHighlighter(SearchRequest& req, FieldResolver& fields,
                                               const api::Highlight& spec, const Query* overrideQuery) {
  return std::make_shared<Highlighter>(req, fields, spec, overrideQuery);
}

} // namespace luxir
