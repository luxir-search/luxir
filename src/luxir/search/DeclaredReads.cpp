// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "DeclaredReads.h"

#include <algorithm>
#include <map>
#include <memory_resource>
#include <set>
#include <tuple>

#include "luxir/analysis/Analyzer.h"
#include "luxir/query/CatalogPredicates.h"
#include "luxir/query/QueryPruning.h"
#include "luxir/query/SimpleQueryParser.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/Schema.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/store/AcquireRound.h"
#include "luxir/util/IoContext.h"

namespace luxir {

namespace {

using Mode = DeclaredReads::Lookup::Mode;

// A lookup the walk found: the field, how it looks up, the term it seeks
// (TERM), the prefix it scans (SCAN, empty when unknown) or the lower bound
// of a term range (BLOCK), and whether the query reads the term's positions.
struct Found {
  std::string_view field;
  Mode mode;
  std::string term;
  bool positions = false;
};

// Walks the term-level queries of a request for the lookups parsing makes:
// match, phrase, multi_match and any_of terms (analyzed as the parser does),
// the fields that prefix, fuzzy, pattern and term range queries look up, and
// what simple_query_string parses to. Only physical field names are
// resolved; what the walk misses is read on demand.
// Positions are declared for the terms of a phrase that stays one (two
// terms at least: one term is a term query), and for no other query.
class TermWalk {
  const Schema& schema;
  std::vector<Found>& out;
  std::pmr::memory_resource& arena;  // holds parsed simple queries, which `out` points into

  // The terms of a phrase over `field`, found since `first`, read positions.
  void phrase(size_t first) {
    if (out.size() - first < 2) return;
    for (size_t i = first; i < out.size(); ++i) out[i].positions = true;
  }

  void terms(std::string_view field, std::string_view text) {
    auto* type = schema.getFieldTypePtr(field);
    if (!type) return;
    if (type->type() == FieldType::TEXT) {
      auto& textType = static_cast<TextFieldType&>(*type);
      if (!textType.analyzer_) return lookup(field, Mode::ROUTE);
      auto chain = textType.analyzer_->createChain();
      Token& token = chain->getToken();
      PackedTerm::TermBuffer scratch;
      chain->setValue(text);
      chain->reset();
      while (chain->tail->incrementToken()) {
        if (auto fitted = PackedTerm::fitTerm(type->longTerms, token.text, scratch)) {
          out.push_back({field, Mode::TERM, std::string(*fitted)});
        }
      }
    } else if (type->type() == FieldType::STRING || type->type() == FieldType::ID) {
      std::string term(text);
      if (auto* string = dynamic_cast<StrFieldType*>(type)) string->normalize(term);
      PackedTerm::TermBuffer scratch;
      if (auto fitted = PackedTerm::fitTerm(type->longTerms, term, scratch)) {
        out.push_back({field, Mode::TERM, std::string(*fitted)});
      }
    }
  }

  // A term given analyzed: only fitted, as the parser does.
  void analyzed(std::string_view field, std::string_view term) {
    auto* type = schema.getFieldTypePtr(field);
    if (!type || type->type() != FieldType::TEXT) return;
    PackedTerm::TermBuffer scratch;
    if (auto fitted = PackedTerm::fitTerm(type->longTerms, term, scratch)) {
      out.push_back({field, Mode::TERM, std::string(*fitted)});
    }
  }

  void lookup(std::string_view field, Mode mode, std::string term = {}) {
    auto* type = schema.getFieldTypePtr(field);
    if (type && (type->type() == FieldType::TEXT || type->type() == FieldType::STRING
                 || type->type() == FieldType::ID)) {
      out.push_back({field, mode, std::move(term)});
    }
  }

  // A literal folded as the parser folds one it does not tokenize
  // (QueryBuilder::normalizeLiteral): the field's chain normalizes it, ID
  // keeps it verbatim.
  std::optional<std::string> literal(std::string_view field, std::string_view text) {
    auto* type = schema.getFieldTypePtr(field);
    if (!type) return std::nullopt;
    std::string folded(text);
    if (type->type() == FieldType::TEXT) {
      auto& textType = static_cast<TextFieldType&>(*type);
      if (!textType.analyzer_) return std::nullopt;
      textType.analyzer_->createChain()->normalizeTerm(folded);
    } else if (auto* string = dynamic_cast<StrFieldType*>(type)) {
      string->normalize(folded);
    } else if (type->type() != FieldType::ID) {
      return std::nullopt;
    }
    return folded;
  }

  static std::optional<std::string_view> text(const api::Val* value) {
    if (!value) return std::nullopt;
    if (auto* string = std::get_if<std::string_view>(&value->kind)) return *string;
    return std::nullopt;
  }

  void queries(std::span<const api::Query> list) {
    for (const auto& q : list) query(q);
  }

  template <class View>
  void query(const View& view) {
    if (view) query(*view);
  }

  void visit(const api::Match& q) {
    if (auto value = text(q.val ? &*q.val : nullptr)) terms(q.field, *value);
    else lookup(q.field, Mode::ROUTE);
  }
  void visit(const api::PhraseQuery& q) {
    size_t first = out.size();
    if (!q.text.empty()) terms(q.field, q.text);
    for (auto word : q.words) terms(q.field, word);
    for (auto term : q.terms) analyzed(q.field, term);
    phrase(first);
  }
  void visit(const api::MultiMatchQuery& q) {
    for (const auto& weighted : q.fields) {
      size_t first = out.size();
      if (!q.text.empty()) terms(weighted.field, q.text);
      if (q.phrase) phrase(first);  // a phrase on TEXT fields, a match on others
    }
  }
  // String values are terms the parser folds and fits as a match does (a
  // TEXT value must be one token); other values it renders, so the walk
  // routes those.
  void visit(const api::AnyOfQuery& q) {
    if (!q.values) return;
    size_t first = out.size();
    bool other = false;
    auto value = [&](const api::Val& v) {
      if (auto* string = std::get_if<std::string_view>(&v.kind)) terms(q.field, *string);
      else other = true;
    };
    if (auto* list = std::get_if<api::ArrStr>(&q.values->kind)) {
      for (auto string : list->v) terms(q.field, string);
    } else if (auto* values = std::get_if<api::ArrVal>(&q.values->kind)) {
      for (const auto& v : values->v) value(v);
    } else {
      value(*q.values);
    }
    // The parser looks each distinct term up once, so the many rule counts it once.
    std::sort(out.begin() + (ptrdiff_t)first, out.end(), [](const Found& a, const Found& b) { return a.term < b.term; });
    out.erase(std::unique(out.begin() + (ptrdiff_t)first, out.end(),
                          [](const Found& a, const Found& b) { return a.term == b.term; }), out.end());
    if (other) lookup(q.field, Mode::ROUTE);
  }
  void visit(const api::PrefixQuery& q) {
    // The prefix the query keeps, fitted, bounds the scan by the dictionary
    // bounds; a case-insensitive prefix expands to variants, so it does not.
    std::string prefix;
    auto* type = schema.getFieldTypePtr(q.field);
    if (auto folded = q.case_insensitive || !type ? std::nullopt : literal(q.field, q.prefix)) {
      prefix = PackedTerm::fitPrefix(type->longTerms, *folded);
    }
    lookup(q.field, Mode::SCAN, std::move(prefix));
  }
  void visit(const api::FuzzyQuery& q) { lookup(q.field, Mode::SCAN); }
  // A term range seeks the ceil of its lower bound and reads on from there:
  // that block, then the whole dictionary if it crosses one. Without a lower
  // bound it reads from the first term, which is a scan.
  void visit(const api::RangeQuery& q) {
    if (q.relation != api::RangeQuery::Relation::INTERSECTS) return;  // range fields only
    const api::Val* lower = q.gte ? &*q.gte : q.gt ? &*q.gt : nullptr;
    if (!lower) return lookup(q.field, Mode::SCAN);
    auto bound = text(lower);
    auto folded = bound ? literal(q.field, *bound) : std::nullopt;
    auto* type = schema.getFieldTypePtr(q.field);
    PackedTerm::TermBuffer scratch;
    auto fitted = folded ? PackedTerm::fitTerm(type->longTerms, *folded, scratch) : std::nullopt;
    if (fitted) lookup(q.field, Mode::BLOCK, std::string(*fitted));
    else lookup(q.field, Mode::ROUTE);
  }
  // Parsed as the parser parses it, into the structured queries it splices
  // in; an envelope it rejects reads only the fields' routing data.
  void visit(const api::SimpleQuery& q) {
    if (q.fields.empty()) return;
    try {
      // The parser uses the coerce context only to validate DATE field:value
      // arms, which look up no dictionary; the default one is enough here.
      SimpleQueryOptions options{CoerceContext{}};
      options.fields = q.fields;
      options.schema = const_cast<Schema*>(&schema);  // read only: the snapshot is immutable
      options.allowed_fields = q.allowed_fields;
      options.operator_ = q.operator_;
      options.min_match = q.min_match;
      auto result = parseSimpleQuery(q.q, options, arena);
      if (result.root) query(*result.root);
    } catch (const std::exception&) {
      for (auto field : q.fields) lookup(field, Mode::ROUTE);
    }
  }
  void visit(const api::WildcardQuery& q) { lookup(q.field, Mode::SCAN); }
  void visit(const api::RegexQuery& q) { lookup(q.field, Mode::SCAN); }
  void visit(const api::BooleanQuery& q) {
    queries(q.filter);
    queries(q.required);
    queries(q.optional);
    queries(q.prohibited);
  }
  void visit(const api::ConstantScoreQuery& q) { query(q.query); }
  void visit(const api::BoostQuery& q) { query(q.query); }
  void visit(const api::RescoreQuery& q) { query(q.query); }
  void visit(const api::DisMaxQuery& q) { queries(q.queries); }
  template <class Other>
  void visit(const Other&) {}  // no dictionary lookup, or one the walk does not resolve

  template <class Ops>
  void ops(const Ops& map) {
    for (const auto& entry : map) op(*entry.second);
  }

public:
  TermWalk(const Schema& schema, std::vector<Found>& out, std::pmr::memory_resource& arena)
      : schema(schema), out(out), arena(arena) {}

  void query(const api::Query& q) {
    std::visit([&](const auto& kind) { visit(kind); }, q.kind);
  }

  void op(const api::SearchOp& op) {
    if (op.domain) {
      query(op.domain->query);
      queries(op.domain->filter);
    }
    if (auto* top = std::get_if<api::TopDocs>(&op.kind)) {
      query(top->query);
      for (const auto& filter : top->filter) query(filter.query);
      ops(top->ops);
    } else if (auto* facet = std::get_if<api::QueryFacet>(&op.kind)) {
      for (const auto& bucket : facet->buckets) query(bucket.query);
      ops(facet->ops);
    }
  }

  void request(const api::SearchRequest& request) { ops(request.ops); }
};

}  // namespace

// The parts of one round, by segment, with their bytes counted against the cap.
struct DeclaredReads::Round {
  enum class Added { HELD, DECLARED, DROPPED };

  DeclaredReads& owner;
  std::vector<std::pair<Segment*, std::vector<SegmentCore::Part>>> segments;
  std::set<std::tuple<SegmentCore*, uint64_t, uint64_t>> seen;

  Added add(Segment& segment, field_parts::Slice part, ReadClass readClass) {
    if (!part) return Added::HELD;
    auto& core = segment.segmentCore();
    if (core.held(part)) return Added::HELD;
    if (!seen.emplace(&core, part.location.raw(), part.bytes).second) return Added::DECLARED;
    if (owner.maxBytes && owner.bytes + part.bytes > owner.maxBytes) {
      owner.dropped += part.bytes;
      return Added::DROPPED;
    }
    owner.bytes += part.bytes;
    if (segments.empty() || segments.back().first != &segment) {
      auto found = std::ranges::find(segments, &segment, &decltype(segments)::value_type::first);
      if (found == segments.end()) segments.emplace_back(&segment, std::vector<SegmentCore::Part>());
      else std::iter_swap(found, segments.end() - 1);
    }
    segments.back().second.push_back({part, readClass});
    return Added::DECLARED;
  }
};

DeclaredReads::DeclaredReads(IndexReader& reader, const Schema& schema, const api::SearchRequest& request,
                             uint64_t maxBytes)
    : reader(reader), maxBytes(maxBytes) {
  std::pmr::monotonic_buffer_resource arena;
  std::vector<Found> found;
  TermWalk(schema, found, arena).request(request);
  auto segments = reader.segments();
  for (auto& lookup : found) {
    auto present = reader.field(lookup.field);
    if (!present.exists()) continue;
    for (size_t i = 0; i < segments.size(); ++i) {
      const auto* record = present.at(i);
      if (!record || !record->terms()) continue;
      // A segment whose dictionary bounds prove the term (or every term with
      // the prefix) absent is not read, as TermFactsCache::termAbsent skips it.
      if (!QueryPruning::disableForTests) {
        if (lookup.mode == Mode::TERM && proof::recordExcludesTerm(record, lookup.term)) continue;
        const auto* bounds = record->dictionaryBounds();
        if (lookup.mode == Mode::SCAN && bounds && proof::boundsExcludePrefix(*bounds, lookup.term)) continue;
        if (lookup.mode == Mode::BLOCK && bounds
            && proof::boundsExcludeTermRange(*bounds, lookup.term, true, std::nullopt, true)) continue;
      }
      // `field` views the reader's field registry, which outlives the lookups.
      lookups.push_back({.segment = &segments[i],
                         .record = record,
                         .mode = lookup.mode,
                         .term = lookup.term,
                         .positions = lookup.positions,
                         .field = present.name()});
    }
  }
  countMany();
}

void DeclaredReads::countMany() {
  // A lookup reads a block and a term's docs: an enum that seeks more terms
  // than POINT_READS allows holds the dictionary and run docs whole.
  std::map<const DecodedFieldRecord*, int32_t> terms;
  for (const auto& lookup : lookups) {
    if (lookup.mode == Mode::TERM && !lookup.done) ++terms[lookup.record];
  }
  for (auto& lookup : lookups) lookup.many = 2 * terms[lookup.record] > TermsEnum::POINT_READS;
}

namespace {

// Counts the batches an overlay issues, which go on to the round.
class CountingBatches final : public AcquireBatches {
  AcquireBatches& inner;

public:
  size_t count = 0;
  explicit CountingBatches(AcquireBatches& inner) : inner(inner) {}
  void acquire(InputFile& file, std::span<const ByteRange> ranges, Take take) override {
    ++count;
    inner.acquire(file, ranges, std::move(take));
  }
};

}  // namespace

bool DeclaredReads::declareMembership(AcquireRound& round) {
  // The probes by segment, each distinct one once.
  struct Entry {
    Segment* segment;
    TermMembership::Probe probe;
  };
  std::vector<Entry> probes;
  for (auto& lookup : lookups) {
    if (lookup.mode == Mode::TERM && lookup.segment->hasTermMembership()) {
      probes.push_back({lookup.segment, {lookup.field, lookup.term}});
    }
  }
  std::ranges::sort(probes, [](const Entry& a, const Entry& b) {
    return std::tuple(a.segment->ord, a.probe.field, a.probe.term) < std::tuple(b.segment->ord, b.probe.field, b.probe.term);
  });
  auto [tail, end] = std::ranges::unique(probes, [](const Entry& a, const Entry& b) {
    return a.segment == b.segment && a.probe.field == b.probe.field && a.probe.term == b.probe.term;
  });
  probes.erase(tail, end);
  CountingBatches batches(round);
  std::vector<std::shared_ptr<AuxReader>> readers;
  std::vector<TermMembership::Probe> group;
  for (size_t begin = 0; begin < probes.size();) {
    size_t last = begin;
    group.clear();
    for (; last < probes.size() && probes[last].segment == probes[begin].segment; ++last) group.push_back(probes[last].probe);
    probes[begin].segment->acquireMembershipProbes(group, batches, readers);
    begin = last;
  }
  for (auto& reader : readers) round.keep(std::move(reader));
  return batches.count > 0;
}

void DeclaredReads::applyMembership() {
  if (QueryPruning::disableForTests) return;
  bool dropped = false;
  for (auto& lookup : lookups) {
    if (lookup.mode != Mode::TERM || !lookup.segment->hasTermMembership()) continue;
    // A proven-absent term has no block or postings to read here.
    if (lookup.segment->membershipProvesAbsent(lookup.field, lookup.term)) dropped = lookup.done = true;
  }
  if (dropped) countMany();
}

DeclaredReads::~DeclaredReads() = default;

bool DeclaredReads::needed(IndexReader& reader) {
  return !std::ranges::all_of(reader.segments(), [](const Segment& segment) {
    return segment.segmentCore().holdsFree();
  });
}

// Declares the next part the lookup reads that the segment does not hold.
void DeclaredReads::advance(Lookup& lookup, Round& round) {
  auto& segment = *lookup.segment;
  if (!lookup.terms) {
    // Round 1: the routing data, and the dictionary when it is read whole.
    auto dictionary = lookup.record->terms()->dictionaryBlocks();
    bool whole = lookup.mode == Mode::SCAN
        || (lookup.mode != Mode::ROUTE && (lookup.many || TermsEnum::readsWhole(segment.segmentCore(), dictionary)));
    auto routing = round.add(segment, TermsEnum::navigationPart(*lookup.record), ReadClass::METADATA);
    auto blocks = whole ? round.add(segment, dictionary, ReadClass::DATA) : Round::Added::HELD;
    bool seeks = lookup.mode == Mode::TERM || lookup.mode == Mode::BLOCK;
    if (routing == Round::Added::DROPPED || blocks == Round::Added::DROPPED || !seeks) {
      lookup.done = true;
      return;
    }
    if (routing == Round::Added::DECLARED || blocks == Round::Added::DECLARED) return;
    lookup.terms = pool.make<TermsEnum>(pool, segment.postingsReader(), *lookup.record);
    if (lookup.many) lookup.terms->readWhole();
  }
  // Round 2: the block the term (or a range's lower bound) lands in.
  switch (round.add(segment, lookup.terms->seekPart(lookup.term), ReadClass::DATA)) {
    case Round::Added::DECLARED: return;
    case Round::Added::DROPPED: lookup.done = true; return;
    case Round::Added::HELD: break;
  }
  if (lookup.mode == Mode::BLOCK) {
    lookup.done = true;  // a range's postings are its scan's, read on demand
    return;
  }
  // Round 3: the postings of a term the segment holds, and its positions
  // when the query reads them.
  lookup.done = true;
  if (!lookup.terms->probe(lookup.term)) return;
  lookup.terms->postingsParts([&](field_parts::Slice part) { round.add(segment, part, ReadClass::DATA); });
  if (lookup.positions) round.add(segment, lookup.terms->positionsPart(), ReadClass::DATA);
}

void DeclaredReads::declarePlanned(const PlannedRead& read, Round& round) {
  auto segments = read.view->segments();
  for (size_t i = 0; i < segments.size(); ++i) {
    if (read.term && (i >= read.term->postingsStates.size() || !read.term->postingsStates[i])) continue;
    if (read.mask && !read.mask->test(i)) continue;  // the root reads nothing there
    const auto* record = read.field->segInfos.at(i);
    if (!record) continue;
    switch (read.kind) {
      case PlannedRead::Kind::NORMS:
        if (!record->norms()) break;
        round.add(segments[i], record->normsValues(segments[i].maxDoc()), ReadClass::DATA);
        if (record->docsWithField != segments[i].maxDoc()) {
          round.add(segments[i], record->docsBitmap(), ReadClass::DATA);
        }
        break;
    }
  }
}

namespace {

bool issueLive(std::vector<std::shared_ptr<SegmentLive>>& live, AcquireRound& acquire) {
  bool issued = false;
  for (auto& root : live) {
    if (root->acquireAhead(acquire)) {
      acquire.keep(root);
      issued = true;
    }
  }
  live.clear();
  return issued;
}

}  // namespace

bool DeclaredReads::next(AcquireRound& acquire) {
  Round round{*this, {}, {}};
  std::vector<std::shared_ptr<SegmentLive>> live;
  if (!planned) {
    if (!liveDeclared) {
      // The live docs of every segment with deletes go with the first round.
      liveDeclared = true;
      for (auto& segment : reader.segments()) {
        auto& root = segment.rootLive();
        if (root && segment.hasDeletes()) live.push_back(root);
      }
    }
    // Membership overlays first: their probes are small, and a segment
    // proven to lack a term has no dictionary or postings read for it.
    if (!membershipDeclared) {
      membershipDeclared = true;
      if (declareMembership(acquire)) {
        // The live docs go out with the probes, not after them.
        issueLive(live, acquire);
        countAcquireRound();
        return true;
      }
    }
    if (!membershipApplied) {
      membershipApplied = true;
      applyMembership();
    }
    // Routing data, blocks, postings: three rounds at most. A part a failed
    // batch left unheld is read on demand, not declared again and again.
    if (++termRounds <= 3) {
      for (auto& lookup : lookups) {
        if (!lookup.done) advance(lookup, round);
      }
    }
  } else {
    for (const auto& read : registered.take()) declarePlanned(read, round);
  }
  bool issued = issueLive(live, acquire);
  for (auto& [segment, parts] : round.segments) {
    segment->segmentCore().acquireParts(parts, acquire);
    acquire.keep(segment->segmentCoreShared());
    issued = true;
  }
  if (issued) countAcquireRound();
  return issued;
}

}  // namespace luxir
