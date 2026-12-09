// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/Signal.h"
#include <algorithm>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <glaze/glaze.hpp>

#include "CountingStorage.h"
#include "ExampleSearch.h"
#include "ExampleSort.h"
#include "luxir/api/build.h"
#include "ExampleQuery.h"
#include "luxir/plugin/Registries.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/reader/TermMembership.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/InputFile.h"
#include "luxir/store/ResourceReadScope.h"
#include "test/StrictStorage.h"

namespace luxir::example {

namespace {

// Filter: reverses the bytes of every token (ASCII only, which is all the
// tests feed it). Rewrites into its own buffer per the token borrow contract.
class ReverseFilter : public TokenFilter {
  std::string buf;

public:
  explicit ReverseFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    buf.assign(token.text.rbegin(), token.text.rend());
    token.text = buf;
    return true;
  }

  void normalizeTerm(std::string& term) override {
    TokenFilter::normalizeTerm(term);
    std::reverse(term.begin(), term.end());
  }
};

// Filter: sets positionLength to 2 on tokens that start with 'x', as a filter
// emitting a two-word synonym would.
class Span2Filter : public TokenFilter {
public:
  explicit Span2Filter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    if (!token.text.empty() && token.text[0] == 'x') token.positionLength = 2;
    return true;
  }
};

// Filter: rewrites every token to "text|wordClass|script|positionLength", what
// a downstream plugin filter can read of a token's attributes. wordClass() and
// script() classify the input word on the first read unless the tokenizer
// already stored them.
class DescribeFilter : public TokenFilter {
  std::string buf;

public:
  explicit DescribeFilter(std::unique_ptr<TokenStream> source) : TokenFilter(std::move(source)) {}

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    buf.assign(token.text);
    buf += '|';
    buf += wordClassName(token.wordClass());
    buf += '|';
    buf += scriptName(token.script());
    buf += '|';
    buf += std::to_string(token.positionLength);
    token.text = buf;
    return true;
  }
};

// Char filter: removes every 'x'. The base class records each deletion, so
// token offsets map back to the source.
class StripXFilter : public CharFilter {
  void filter() override {
    for (size_t i = input.find('x'); i != std::string_view::npos; i = input.find('x', i + 1)) replace(i, i + 1, "");
  }
};

// Merge segments with overlapping bounds on a numeric or string field to
// keep the merged segment's range narrow.
class BoundsOverlapPolicy : public MergePolicy {
  std::string field;
  int64_t minSegments;
  bool committedOnly;

  template <class T>
  struct Range {
    T lower;
    std::optional<std::pair<T, bool>> upper;  // Value and inclusivity, or unbounded.
    uint64_t segId;
    bool lowerInclusive = true;
  };

  template <class T>
  void appendGroups(std::vector<Range<T>>& ranges, std::vector<MergeSpec>& merges) const {
    // A closed lower endpoint comes first when values tie.
    std::ranges::sort(ranges, {}, [](const Range<T>& range) {
      return std::pair(range.lower, !range.lowerInclusive);
    });
    MergeSpec group;
    std::optional<std::pair<T, bool>> groupUpper;
    auto close = [&] {
      if ((int64_t)group.size() >= minSegments) merges.push_back(group);
      group.clear();
    };
    for (const auto& range : ranges) {
      if (!group.empty() && groupUpper) {
        const auto& [value, inclusive] = *groupUpper;
        if (value < range.lower || (value == range.lower && !(inclusive && range.lowerInclusive))) close();
      }
      if (group.empty() || (groupUpper && (!range.upper || *groupUpper < *range.upper))) {
        groupUpper = range.upper;
      }
      group.push_back(range.segId);
    }
    close();
  }

public:
  BoundsOverlapPolicy(std::string field, int64_t minSegments, bool committedOnly)
    : field(std::move(field)), minSegments(minSegments), committedOnly(committedOnly) {}

  std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const override {
    Signal::emit("boundsPolicyRead");
    using field_parts::DictionaryBounds;
    std::vector<Range<int64_t>> numbers;
    std::vector<Range<std::string_view>> terms;
    for (const auto& segment : segments) {
      if (committedOnly && !segment.firstCommitTime) continue;
      auto header = segment.summary->field(field);
      if (!header) continue;
      if (const auto* bounds = std::get_if<field_parts::ScalarBounds>(&header->bounds)) {
        numbers.push_back({bounds->min, std::pair(bounds->max, true), segment.segId});
      } else if (const auto* bounds = std::get_if<DictionaryBounds>(&header->bounds);
                 bounds && header->type == FieldType::STRING) {
        std::optional<std::pair<std::string_view, bool>> upper;
        if (bounds->upperMode != DictionaryBounds::Upper::UNBOUNDED) {
          upper.emplace(std::string_view(bounds->upper), bounds->upperMode == DictionaryBounds::Upper::INCLUSIVE);
        }
        // A rounded lower endpoint is a strict prefix of the first term.
        terms.push_back({std::string_view(bounds->lower), upper, segment.segId,
                         bounds->lowerMode == DictionaryBounds::Lower::EXACT});
      }
    }
    std::vector<MergeSpec> merges;
    appendGroups(numbers, merges);
    appendGroups(terms, merges);
    return merges;
  }
};

// Field type "pair": {"a": <int>, "b": <int>} (with params {"multi": true},
// an array of them). Derives two INT columns, a keyword "<a><separator><b>"
// and the pair packed into 16 bytes in a column-only STRING, which is what
// project() decodes back into the object.
class PairType : public PluginFieldType {
public:
  enum Field { A, B, KEY, PACKED };
  std::string separator;
  bool multi;

  PairType(std::string separator, bool multi) : separator(std::move(separator)), multi(multi) {
    fields = {{.suffix = "a", .kind = DerivedField::Kind::INT, .multi = multi},
              {.suffix = "b", .kind = DerivedField::Kind::INT, .multi = multi},
              {.suffix = "key", .kind = DerivedField::Kind::STRING, .multi = multi},
              {.suffix = "packed", .kind = DerivedField::Kind::STRING, .multi = multi, .index = false,
               .opaque = true}};
  }

  // The defaults filled in, so {} and {"separator": ":"} are one definition.
  std::string canonicalParams() const override {
    glz::generic_sorted_u64 params;
    params["separator"] = separator;
    params["multi"] = multi;
    return glz::write_json(params).value_or("");
  }

  void index(const api::Val& value, DerivedSink& sink) const override {
    if (auto* list = std::get_if<api::ArrVal>(&value.kind); list && multi) {
      for (const auto& element : list->v) indexPair(element, sink);
    } else {
      indexPair(value, sink);
    }
  }

  bool projects() const override { return true; }

  void project(const DerivedValues& values, api::Val& out, std::pmr::memory_resource& mr) const override {
    const api::Val* packed = values.get(PACKED);
    if (packed == nullptr) return;
    if (!multi) {
      out = pairValue(std::get<std::string_view>(packed->kind), mr);
      return;
    }
    // A multi pair keeps a sorted set of packed values, so pairs come back in that order.
    const auto& all = std::get<api::ArrStr>(packed->kind).v;
    api::ArrVal list;
    auto* items = api::build::allocArray(list.v, all.size(), mr);
    for (size_t i = 0; i < all.size(); i++) items[i] = pairValue(all[i], mr);
    out.kind = list;
  }

private:
  static int64_t member(const api::Map& map, std::string_view name) {
    const auto* found = map.fields.find(name);
    if (found == nullptr) throw std::invalid_argument("'" + std::string(name) + "' is required");
    if (auto* i = std::get_if<int64_t>(&(*found)->kind)) return *i;
    throw std::invalid_argument("'" + std::string(name) + "' must be an integer");
  }

  void indexPair(const api::Val& value, DerivedSink& sink) const {
    auto* map = std::get_if<api::Map>(&value.kind);
    if (map == nullptr) throw std::invalid_argument("expected an object {\"a\": <int>, \"b\": <int>}");
    for (const auto& entry : map->fields) {
      if (entry.first != "a" && entry.first != "b") {
        throw std::invalid_argument("unknown member '" + std::string(entry.first) + "'");
      }
    }
    int64_t a = member(*map, "a"), b = member(*map, "b");
    sink.integer(A, a);
    sink.integer(B, b);
    sink.string(KEY, std::to_string(a) + separator + std::to_string(b));
    char bytes[16];
    std::memcpy(bytes, &a, 8);
    std::memcpy(bytes + 8, &b, 8);
    sink.string(PACKED, std::string_view(bytes, 16));
  }

  // Null for bytes this type did not write.
  static api::Val pairValue(std::string_view bytes, std::pmr::memory_resource& mr) {
    if (bytes.size() != 16) return {};
    int64_t a, b;
    std::memcpy(&a, bytes.data(), 8);
    std::memcpy(&b, bytes.data() + 8, 8);
    api::Map map;
    auto* va = api::build::mapSlot<api::Val>(map.fields, 2, "a", mr);
    va->kind = a;
    api::build::mapSlot<api::Val>(map.fields, 2, "b", mr)->kind = b;
    api::Val out;
    out.kind = map;
    return out;
  }
};

// Field type "spot": {"label": <text>, "lat": <num>, "lon": <num>, "tokens":
// [[<term>, <position>], ...]}. Derives a geo point, the analyzed label, and
// pre-analyzed tokens (a TEXT field): the given tokens, else the label's
// letters at their offsets. Not retrievable. Given positions go to the sink
// unchecked, so decreasing ones fail the document as a type fault.
class SpotType : public PluginFieldType {
public:
  enum Field { AT, LABEL, LETTERS };

  SpotType() {
    fields = {{.suffix = "at", .kind = DerivedField::Kind::GEO_POINT},
              {.suffix = "label", .kind = DerivedField::Kind::TEXT, .column = false, .analyzer = "english"},
              {.suffix = "letters", .kind = DerivedField::Kind::TEXT, .column = false}};
  }

  void index(const api::Val& value, DerivedSink& sink) const override {
    auto* map = std::get_if<api::Map>(&value.kind);
    if (map == nullptr) throw std::invalid_argument("expected an object");
    auto number = [&](std::string_view name) {
      const auto* found = map->fields.find(name);
      if (found == nullptr) throw std::invalid_argument("'" + std::string(name) + "' is required");
      if (auto* d = std::get_if<double>(&(*found)->kind)) return *d;
      if (auto* i = std::get_if<int64_t>(&(*found)->kind)) return (double)*i;
      throw std::invalid_argument("'" + std::string(name) + "' must be a number");
    };
    sink.point(AT, number("lat"), number("lon"));
    const auto* tokens = map->fields.find("tokens");
    if (tokens != nullptr) {
      const auto* list = std::get_if<api::ArrVal>(&(*tokens)->kind);
      if (list == nullptr) throw std::invalid_argument("'tokens' must be an array");
      for (const auto& token : list->v) {
        const auto* pair = std::get_if<api::ArrVal>(&token.kind);
        const std::string_view* term = pair && pair->v.size() == 2
            ? std::get_if<std::string_view>(&pair->v[0].kind) : nullptr;
        const int64_t* position = term ? std::get_if<int64_t>(&pair->v[1].kind) : nullptr;
        if (position == nullptr) throw std::invalid_argument("each token must be [<term>, <position>]");
        sink.token(LETTERS, *term, (int32_t)*position);
      }
    }
    if (const auto* label = map->fields.find("label")) {
      const auto* text = std::get_if<std::string_view>(&(*label)->kind);
      if (text == nullptr) throw DocumentError("'label' must be a string", "invalid_label");
      sink.text(LABEL, *text);
      for (size_t i = 0; tokens == nullptr && i < text->size(); i++) {
        if ((*text)[i] != ' ') sink.token(LETTERS, text->substr(i, 1), (int32_t)i);
      }
    }
  }
};

void noParams(const api::AnalyzerComponent& def) {
  if (!def.params.empty()) throw std::invalid_argument("'" + std::string(def.name) + "' takes no parameters");
}

namespace {

// How example_field_list overlays open: 0 normally, 1 throws SegmentCorruptError
// (what invalid bytes do), 2 throws another exception.
std::atomic<int> overlayOpenMode{0};

std::shared_ptr<AuxReader> openFieldList(std::span<const std::shared_ptr<InputFile>> files, const api::AuxIndexInfo& info);

class FieldListOverlay final : public SegmentOverlayKind {
  bool fail;

public:
  explicit FieldListOverlay(bool fail) : fail(fail) {}
  std::optional<SegmentOverlayOutput> build(const SegmentOverlayBuild& request) const override {
    if (fail) throw std::runtime_error("example_field_list: failing as asked");
    if (!currentReadScope()) throw std::logic_error("example_field_list: no read scope bound");
    std::string text;
    for (const auto& field : request.fields) text += field + "\n";
    auto file = request.dir.createFile(request.fileName(0));
    OutputStream os;
    os.setFile(&*file);
    os.write(text.data(), text.size());
    os.close();
    request.dir.finishFile(*file);
    SegmentOverlayOutput output;
    output.files.push_back(file->descriptor());
    const std::string meta = std::to_string(request.fields.size());
    output.meta.assign((const std::byte*)meta.data(), (const std::byte*)meta.data() + meta.size());
    return output;
  }
};

}  // namespace

// Public to the example's tests: what an example_field_list overlay holds.
class FieldListReader final : public AuxReader {
  std::string name;

public:
  std::string fields;
  std::string meta;
  FieldListReader(const api::AuxIndexInfo& info, std::string fields)
      : AuxReader(info.gen, info.built_core_gen), name(info.name), fields(std::move(fields)),
        meta((const char*)info.opaque_meta.data(), info.opaque_meta.size()) {}
  std::string_view getKind() const override { return "example_field_list"; }
  std::string_view getName() const override { return name; }
};

namespace {

std::shared_ptr<AuxReader> openFieldList(std::span<const std::shared_ptr<InputFile>> files, const api::AuxIndexInfo& info) {
  if (overlayOpenMode == 1) throw SegmentCorruptError("example_field_list: invalid bytes");
  if (overlayOpenMode == 2) throw std::runtime_error("example_field_list: storage failure");
  // The reader keeps a copy, so the pin lasts only for the open.
  ResourceReadScope reads(ReadRole::PERSISTENT);
  ReadView bytes = reads.scope.pin(ReadPart::wholeFile(*files.front(), PartKind::OVERLAY).whole());
  return std::make_shared<FieldListReader>(info, std::string(std::string_view(bytes)));
}

}  // namespace

namespace {

// Claims every term with its prefix is absent from the covered fields, true or
// not: the tests use it to show what pruning does with a proof. The proof
// reads the overlay's own file, which must hold the byte it was built with.
class AbsentPrefixOverlay final : public SegmentOverlayKind {
  std::string prefix;

public:
  explicit AbsentPrefixOverlay(std::string prefix) : prefix(std::move(prefix)) {}
  std::optional<SegmentOverlayOutput> build(const SegmentOverlayBuild& request) const override {
    auto file = request.dir.createFile(request.fileName(0));
    OutputStream os;
    os.setFile(&*file);
    os.write("-", 1);
    os.close();
    request.dir.finishFile(*file);
    SegmentOverlayOutput output;
    output.files.push_back(file->descriptor());
    output.meta.assign((const std::byte*)prefix.data(), (const std::byte*)prefix.data() + prefix.size());
    return output;
  }
};

class AbsentPrefixReader final : public AuxReader, public TermMembership {
  std::string name;
  std::string prefix;
  std::shared_ptr<InputFile> file;
  mutable std::mutex mutex;
  mutable int verified = 0;  // 0 not yet read, 1 the file holds its byte, 2 it does not

public:
  AbsentPrefixReader(const api::AuxIndexInfo& info, std::shared_ptr<InputFile> file)
      : AuxReader(info.gen, info.built_core_gen), name(info.name),
        prefix((const char*)info.opaque_meta.data(), info.opaque_meta.size()), file(std::move(file)) {}
  std::string_view getKind() const override { return "example_absent_prefix"; }
  std::string_view getName() const override { return name; }
  const TermMembership* termMembership() const noexcept override { return this; }
  bool provesAbsent(std::string_view, std::string_view term) const noexcept override {
    try {
      std::lock_guard lock(mutex);
      if (verified == 0) {
        // The integrity check: a synchronous read of the overlay's own byte.
        ResourceReadScope reads(ReadRole::PERSISTENT);
        ReadView bytes = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::OVERLAY).whole());
        verified = bytes.size() == 1 && bytes[0] == '-' ? 1 : 2;
      }
      return verified == 1 && term.starts_with(prefix);
    } catch (...) {
      return false;
    }
  }
  std::string_view label() const noexcept override { return "example absent prefix"; }
};

std::shared_ptr<AuxReader> openAbsentPrefix(std::span<const std::shared_ptr<InputFile>> files, const api::AuxIndexInfo& info) {
  if (overlayOpenMode == 1) throw SegmentCorruptError("example_absent_prefix: invalid bytes");
  if (overlayOpenMode == 2) throw std::runtime_error("example_absent_prefix: storage failure");
  return std::make_shared<AbsentPrefixReader>(info, files.front());
}

}  // namespace

// Test-only plugin that exercises the plugin framework: analysis components,
// query types, search ops, HTTP routes, the node lifecycle, and storage
// backends and layers.
class ExamplePlugin : public Plugin {
public:
  static inline std::atomic<bool> throwOnNodeStateCreation{false};

  static void registerFilter(Registries& r, std::string name,
                             std::unique_ptr<TokenStream> (*make)(std::unique_ptr<TokenStream>)) {
    r.analysis.addFilter(name, [name, make](const api::AnalyzerComponent& def) {
      noParams(def);
      struct Factory : TokenFilterFactory {
        std::unique_ptr<TokenStream> (*make)(std::unique_ptr<TokenStream>);
        std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
          return make(std::move(source));
        }
      };
      auto factory = std::make_unique<Factory>();
      factory->name = name;
      factory->make = make;
      return std::unique_ptr<TokenFilterFactory>(std::move(factory));
    });
  }

  static void registerFieldTypes(Registries& r) {
    r.fieldTypes.add("pair", [](const ParamReader& params) -> std::unique_ptr<const PluginFieldType> {
      std::string separator(params.getString("separator", ":"));
      if (separator.empty()) params.fail("separator", "must not be empty");
      return std::make_unique<PairType>(std::move(separator), params.getBool("multi", false));
    });
    r.fieldTypes.add("spot", [](const ParamReader&) -> std::unique_ptr<const PluginFieldType> {
      return std::make_unique<SpotType>();
    });
  }

  PluginInfo info() const override { return {"example", "1.0", "exercises the plugin framework"}; }

  void registerComponents(Registries& r) override {
    r.analysis.addFilter("example_reverse", [](const api::AnalyzerComponent& def) {
      noParams(def);
      struct Factory : TokenFilterFactory {
        std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
          return std::make_unique<ReverseFilter>(std::move(source));
        }
      };
      auto factory = std::make_unique<Factory>();
      factory->name = "example_reverse";
      factory->normalizing = true;
      return std::unique_ptr<TokenFilterFactory>(std::move(factory));
    });
    r.analysis.addCharFilter("strip_x", [](const api::AnalyzerComponent& def) {
      noParams(def);
      struct Factory : CharFilterFactory {
        std::unique_ptr<CharFilter> create() const override { return std::make_unique<StripXFilter>(); }
      };
      auto factory = std::make_unique<Factory>();
      factory->name = "strip_x";
      factory->normalizing = true;
      return std::unique_ptr<const CharFilterFactory>(std::move(factory));
    });

    api::AnalyzerComponent whitespace, stripX, lowercase, reverse;
    whitespace.name = "whitespace";
    stripX.name = "strip_x";
    lowercase.name = "lowercase";
    reverse.name = "example_reverse";
    api::AnalyzerDef example;
    example.tokenizer = whitespace;
    const api::AnalyzerComponent charFilters[] = {stripX};
    const api::AnalyzerComponent filters[] = {lowercase, reverse};
    example.char_filters = charFilters;
    example.filters = filters;
    r.analysis.addAnalyzer("example", example);

    registerFilter(r, "span2", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<Span2Filter>(std::move(source));
    });
    registerFilter(r, "describe", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<DescribeFilter>(std::move(source));
    });
    registerFieldTypes(r);

    r.storage.addBackend("counting_ram", [](const StorageContext& ctx) -> std::unique_ptr<DirectoryFactory> {
      return std::make_unique<CountingRamBackend>(ctx);
    });
    r.storage.addLayer("counting", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext&)
                                       -> std::unique_ptr<DirectoryFactory> {
      return std::make_unique<CountingLayer>(std::move(inner));
    });
    r.storage.addLayer("strict", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext& ctx)
                                     -> std::unique_ptr<DirectoryFactory> {
      auto mode = ctx.params.getString("whole_segment_files", "count");
      if (mode != "count" && mode != "deny") ctx.params.fail("whole_segment_files", "must be count or deny");
      return std::make_unique<test::StrictLayer>(std::move(inner),
          mode == "deny" ? test::StrictWholeFiles::DENY : test::StrictWholeFiles::COUNT);
    });

    r.mergePolicies.add("example_bounds_overlap", [](const MergePolicyContext& ctx) {
      std::string field(ctx.params.requireString("field"));
      int64_t minSegments = ctx.params.getInt("min_segments", 2);
      if (minSegments < 2) ctx.params.fail("min_segments", "must be at least 2");
      return std::make_unique<BoundsOverlapPolicy>(std::move(field), minSegments, ctx.params.getBool("committed_only", false));
    });

    // Writes a file naming the fields it covers; "fail" makes every build throw.
    r.segmentOverlays.add("example_field_list", {
      .maker = [](const SegmentOverlayContext& ctx) -> std::unique_ptr<SegmentOverlayKind> {
        return std::make_unique<FieldListOverlay>(ctx.params.getBool("fail", false));
      },
      .open = openFieldList,
    });

    // The same kind, but queries need it: invalid bytes fail every use.
    r.segmentOverlays.add("example_field_list_required", {
      .maker = [](const SegmentOverlayContext& ctx) -> std::unique_ptr<SegmentOverlayKind> {
        return std::make_unique<FieldListOverlay>(ctx.params.getBool("fail", false));
      },
      .open = openFieldList,
      .policy = OverlayPolicy::REQUIRED,
    });

    r.segmentOverlays.add("example_absent_prefix", {
      .maker = [](const SegmentOverlayContext& ctx) -> std::unique_ptr<SegmentOverlayKind> {
        return std::make_unique<AbsentPrefixOverlay>(std::string(ctx.params.requireString("prefix")));
      },
      .open = openAbsentPrefix,
      .termMembership = true,
    });

    r.query.add("doc_ids", ::example::docIdsDef());
    r.query.add("field_value", ::example::fieldValueDef());
    r.query.add("field_value_alias", ::example::fieldValueDef());
    r.query.add("unscoped_value", ::example::unscopedDef());
    r.searchOps.add("sample_docs", ::example::makeSampleDocs);
    r.searchOps.add("query_count", ::example::makeQueryCount);
    // Adds a "label" column holding the configured text to every emitted hit.
    r.hitDecorators.add("label", [](DecoratorContext&, const ParamReader& params) {
      struct Label : HitDecorator {
        std::string text;
        std::string_view columnName() const override { return "label"; }
        void decorate(std::span<const segdoc>, std::span<const uint32_t> rows,
                      std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
          for (uint32_t row : rows) {
            char* copy = (char*)mr.allocate(text.size(), alignof(char));
            std::memcpy(copy, text.data(), text.size());
            out[row].kind = std::string_view(copy, text.size());
          }
        }
      };
      auto label = std::make_shared<Label>();
      label->text = std::string(params.requireString("text"));
      return label;
    });
    // A request-wide term summary, collected once during serial planning.
    r.hitDecorators.add("ranking_terms", [](DecoratorContext&, const ParamReader&) {
      struct Terms : HitDecorator, QueryVisitor {
        std::string text;
        std::string_view columnName() const override { return "ranking_terms"; }
        void bind(std::span<const QuerySource> sources) override {
          for (const auto& source : sources) {
            if (source.query) source.query->visit(*this, source.context);
          }
        }
        QueryVisitor* sub(Occur occur, const Query&) override {
          return occur == Occur::MUST || occur == Occur::SHOULD ? this : nullptr;
        }
        void term(std::string_view field, std::string_view term, float) override {
          if (!text.empty()) text += ",";
          text += field;
          text += ":";
          text += term;
        }
        void decorate(std::span<const segdoc>, std::span<const uint32_t> rows,
                      std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
          for (uint32_t row : rows) {
            char* copy = (char*)mr.allocate(text.size(), alignof(char));
            std::memcpy(copy, text.data(), text.size());
            out[row].kind = std::string_view(copy, text.size());
          }
        }
      };
      return std::make_shared<Terms>();
    });
    r.sortKinds.add("abs_diff", ::example::makeAbsDiff);
    r.http.add("GET", "/_plugins/example/ping", [](HttpPluginRequest& request, HttpPluginResponse& response) {
      request.node.pluginState<::example::NodeState>("example")->routes++;
      const std::string* echo = request.queryParam("echo");
      response.body = R"({"pong":")" + (echo ? *echo : std::string()) + R"("})";
    });
    // A collection route answered by a search: POST {"ids": [...]} runs sample_docs.
    r.http.add("POST", "/collections/{collection}/_sample", [](HttpPluginRequest& request, HttpPluginResponse& response) {
      response.searchCollection = *request.pathParam("collection");
      response.searchBody = R"({"ops":{"sample":{"sample_docs":)" + std::string(request.body) + "}}}";
    });
  }
  std::unique_ptr<luxir::PluginNodeState> createNodeState(luxir::LuxirNode& node) override {
    if (throwOnNodeStateCreation.load()) throw std::runtime_error("example node state creation failed");
    return std::make_unique<::example::NodeState>(node);
  }
};

}  // namespace

}  // namespace luxir::example

// For the node-construction failure test.
void exampleSetOverlayOpenMode(int mode) { luxir::example::overlayOpenMode = mode; }
void exampleThrowOnNodeStateCreation(bool value) { luxir::example::ExamplePlugin::throwOnNodeStateCreation.store(value); }

LUXIR_PLUGIN(example, luxir::example::ExamplePlugin)
