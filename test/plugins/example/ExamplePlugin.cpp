// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/Signal.h"
#include <algorithm>
#include <mutex>
#include <optional>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "CountingStorage.h"
#include "ExampleSearch.h"
#include "ExampleQuery.h"
#include "ExampleValueFunction.h"
#include "luxir/plugin/Registries.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/store/OutputStream.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/ResourceReadScope.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/reader/TermMembership.h"
#include "luxir/server/LuxirNode.h"
#include "test/StrictStorage.h"
#include "luxir/server/UpdateSubmission.h"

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
  int64_t minCandidates; // Minimum size of the policy's input view.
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
  BoundsOverlapPolicy(std::string field, int64_t minSegments, int64_t minCandidates, bool committedOnly)
    : field(std::move(field)), minSegments(minSegments), minCandidates(minCandidates), committedOnly(committedOnly) {}

  std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const override {
    Signal::emit("boundsPolicyRead");
    if ((int64_t)segments.size() < minCandidates) return {};
    using field_parts::DictionaryBounds;
    std::vector<Range<int64_t>> numbers;
    std::vector<Range<std::string_view>> terms;
    for (const auto& segment : segments) {
      if (committedOnly && !segment.firstCommitTime) continue;
      // A terminal segment is past half of a merge cap: leave it whole.
      if (segment.terminal) continue;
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

void noParams(const api::AnalyzerComponent& def) {
  if (!def.params.empty()) throw std::invalid_argument("'" + std::string(def.name) + "' takes no parameters");
}

// Test hooks for example_field_list. How overlays open: 0 normally, 1 throws
// SegmentCorruptError (what invalid bytes do), 2 throws another exception, 3
// opens nothing.
std::atomic<int> overlayOpenMode{0};
// Builds that throw before builds succeed again: a transient failure, or an
// expired read of the segment when overlayBuildExpired is set.
std::atomic<int> overlayBuildFailures{0};
std::atomic<bool> overlayBuildExpired{false};
// What the kind reports as its version.
std::atomic<uint32_t> overlayVersion{1};

// A segment overlay listing the fields it covers, after a line of its
// "label" and "note" params.
class FieldListOverlay final : public SegmentOverlayKind {
  std::string label;

public:
  explicit FieldListOverlay(std::string label) : label(std::move(label)) {}

  std::optional<SegmentOverlayOutput> build(const SegmentOverlayBuild& request) const override {
    if (!currentReadScope()) throw std::logic_error("example_field_list: no read scope bound");
    for (int left = overlayBuildFailures.load(); left > 0;) {
      if (overlayBuildFailures.compare_exchange_weak(left, left - 1)) {
        if (overlayBuildExpired) {
          throw StorageReadExpiredError(ReadExpiredError({"ram", "example_field_list", "private", "1"}, ESTALE), {});
        }
        throw std::runtime_error("example_field_list: transient failure");
      }
    }
    std::string text = label + "\n";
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

  uint32_t version() const override { return overlayVersion.load(); }
};

class FieldListReader final : public AuxReader {
  std::string name;

public:
  std::string text;  // the overlay file, copied out
  FieldListReader(const api::AuxIndexInfo& info, std::string text)
      : AuxReader(info.gen, info.built_core_gen), name(info.name), text(std::move(text)) {}
  std::string_view getKind() const override { return "example_field_list"; }
  std::string_view getName() const override { return name; }
};

std::shared_ptr<AuxReader> openFieldList(std::span<const std::shared_ptr<InputFile>> files,
                                         const api::AuxIndexInfo& info, ReadRound& round) {
  switch (overlayOpenMode.load()) {
    case 1: throw SegmentCorruptError("example_field_list: invalid bytes");
    case 2: throw std::runtime_error("example_field_list: storage failure");
    case 3: return nullptr;
    default: break;
  }
  if (files.size() != 1) throw SegmentCorruptError("example_field_list: expected one file");
  // The reader copies the bytes, so the round's pin lasts only for the open.
  size_t slot = round.require(ReadPart::wholeFile(*files.front(), PartKind::OVERLAY).whole());
  round.submit();
  round.wait();
  if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
  ReadView bytes = round.view(slot);
  return std::make_shared<FieldListReader>(info, std::string(bytes.data(), bytes.size()));
}

// What example_pair reports as its version, and whether it reads the data of
// its earlier versions.
std::atomic<uint32_t> pairVersion{1};
std::atomic<bool> pairReadsOlder{true};

// A field type whose values are {"a": int, "b": int, "key": "x-y"}. It writes
// a (scaled) into a public output, key into an explicit one, a and b packed
// into a private column the field's retrieval projects back, and key's parts
// as pre-analyzed tokens into a private text output that a bare name searches.
class PairType final : public PluginFieldType {
  int64_t scale;
  size_t a, key, packed, words;

public:
  explicit PairType(int64_t scale) : scale(scale) {
    outputs = {
        {"a", R"({"type": "int"})", OutputAccess::PUBLIC, true},
        {"key", R"({"type": "string"})", OutputAccess::EXPLICIT, true},
        {"packed", R"({"type": "string", "index": "none", "column": true})", OutputAccess::PRIVATE, false},
        {"words", R"({"type": "text"})", OutputAccess::PRIVATE, false},
    };
    bindings.search = "words";
    bindings.value = "a";
    bindings.exists = "a";
    projects = {"packed"};
    a = slot("a");
    key = slot("key");
    packed = slot("packed");
    words = slot("words");
  }

  void index(const api::Val& value, OutputSink& sink) const override {
    const auto* object = std::get_if<api::Map>(&value.kind);
    if (!object) throw std::invalid_argument("expected an object with a, b and key");
    std::optional<int64_t> first, second;
    std::string_view name;
    for (const auto& [field, v] : object->fields) {
      const api::Val& val = *v;
      if (field == "a" && std::holds_alternative<int64_t>(val.kind)) first = val.asInt();
      else if (field == "b" && std::holds_alternative<int64_t>(val.kind)) second = val.asInt();
      else if (field == "key" && std::holds_alternative<std::string_view>(val.kind)) name = val.asString();
      else throw std::invalid_argument("unexpected member '" + std::string(field) + "'");
    }
    if (!first || !second) throw std::invalid_argument("a and b are required integers");
    if (*first == 666) throw std::runtime_error("example_pair: internal failure");
    sink.add(a, *first * scale);
    sink.add(packed, std::to_string(*first) + ":" + std::to_string(*second));
    if (name.empty()) return;
    sink.add(key, name);
    std::vector<PluginToken> tokens;
    int32_t position = 0;
    for (size_t start = 0; start <= name.size();) {
      auto end = std::min(name.find('-', start), name.size());
      tokens.push_back({name.substr(start, end - start), position++});
      start = end + 1;
    }
    sink.tokens(words, tokens);
  }

  void project(const OutputValues& values, api::Val& out, std::pmr::memory_resource& mr) const override {
    const auto* text = values.get(0);
    if (!text) return;
    auto packedText = text->asString();
    auto colon = packedText.find(':');
    api::ArrInt pair;
    auto* ints = api::build::allocArray(pair.v, 2, mr);
    ints[0] = std::stoll(std::string(packedText.substr(0, colon)));
    ints[1] = std::stoll(std::string(packedText.substr(colon + 1)));
    out.kind = pair;
  }

  std::string canonicalParams() const override { return R"({"scale": )" + std::to_string(scale) + "}"; }
  uint32_t version() const override { return pairVersion.load(); }
  // An older version with the same scale (identity params are compact JSON).
  bool readsDataOf(const FieldTypeIdentity& stored) const override {
    return pairReadsOlder.load() && stored.version < version()
        && stored.params == R"({"scale":)" + std::to_string(scale) + "}";
  }
};

// For a string field: the length of each value, as an explicit output a
// field's defaults.sort can name.
class LengthType final : public PluginFieldType {
public:
  LengthType() {
    outputs = {{"len", R"({"type": "int"})", OutputAccess::EXPLICIT, true}};
  }

  void index(const api::Val& value, OutputSink& sink) const override {
    if (const auto* text = std::get_if<std::string_view>(&value.kind)) {
      sink.add(0, (int64_t)text->size());
      return;
    }
    if (const auto* texts = std::get_if<api::ArrStr>(&value.kind)) {
      for (auto text : texts->v) sink.add(0, (int64_t)text.size());
      return;
    }
    throw std::invalid_argument("expected a string");
  }
};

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

std::shared_ptr<AuxReader> openAbsentPrefix(std::span<const std::shared_ptr<InputFile>> files,
                                            const api::AuxIndexInfo& info, ReadRound&) {
  if (overlayOpenMode == 1) throw SegmentCorruptError("example_absent_prefix: invalid bytes");
  if (overlayOpenMode == 2) throw std::runtime_error("example_absent_prefix: storage failure");
  return std::make_shared<AbsentPrefixReader>(info, files.front());
}

}  // namespace

class RejectBadToken : public TokenFilter {
public:
  using TokenFilter::TokenFilter;

  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    if (token.text == "bad") throw std::runtime_error("example filter rejected bad");
    return true;
  }
};

class StackXFilter final : public TokenFilter {
  bool pending = false;

public:
  using TokenFilter::TokenFilter;

  void reset() override {
    pending = false;
    TokenFilter::reset();
  }

  bool incrementToken() override {
    if (std::exchange(pending, false)) {
      token.text = "y";
      token.positionIncrement = 0;
      return true;
    }
    if (!source().incrementToken()) return false;
    pending = token.text == "x";
    return true;
  }
};

// Test-only plugin that exercises the plugin framework: analysis components,
// query types, search ops, HTTP routes, the node lifecycle, and storage
// backends and layers.
class ExamplePlugin : public Plugin {
public:
  static inline std::atomic<bool> throwOnNodeStateCreation{false};

  static void registerFilter(Registries& r, std::string name,
                             std::unique_ptr<TokenStream> (*make)(std::unique_ptr<TokenStream>),
                             std::string_view version = {}) {
    r.analysis.addFilter(name, [name, make, version = std::string(version)](const api::AnalyzerComponent& def) {
      noParams(def);
      struct Factory : TokenFilterFactory {
        std::unique_ptr<TokenStream> (*make)(std::unique_ptr<TokenStream>);
        std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
          return make(std::move(source));
        }
      };
      auto factory = std::make_unique<Factory>();
      factory->name = name;
      factory->version = version;
      factory->make = make;
      return std::unique_ptr<TokenFilterFactory>(std::move(factory));
    });
  }

  PluginInfo info() const override { return {"example", "1.0", "exercises the plugin framework"}; }

  void registerComponents(Registries& r) override {
    registerFilter(r, "example_stack_x", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<StackXFilter>(std::move(source));
    }, "1");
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

    registerFilter(r, "example_reject_bad", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<RejectBadToken>(std::move(source));
    });
    registerFilter(r, "span2", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<Span2Filter>(std::move(source));
    });
    registerFilter(r, "describe", [](std::unique_ptr<TokenStream> source) -> std::unique_ptr<TokenStream> {
      return std::make_unique<DescribeFilter>(std::move(source));
    });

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
      auto minCandidates = ctx.params.getInt("min_candidates", 0);
      if (minCandidates < 0) ctx.params.fail("min_candidates", "must be nonnegative");
      return std::make_unique<BoundsOverlapPolicy>(std::move(field), minSegments, minCandidates,
                                                  ctx.params.getBool("committed_only", false));
    });

    // Writes a file naming the fields it covers. The required variant fails
    // every use of an overlay with invalid bytes.
    for (auto [kind, policy] : {std::pair{"example_field_list", OverlayPolicy::ADVISORY},
                                std::pair{"example_field_list_required", OverlayPolicy::REQUIRED}}) {
      r.segmentOverlays.add(kind, {
        .maker = [](const SegmentOverlayContext& ctx) -> std::unique_ptr<SegmentOverlayKind> {
          return std::make_unique<FieldListOverlay>(std::string(ctx.params.getString("label", "fields")) +
                                                    std::string(ctx.params.getString("note", "")));
        },
        .open = openFieldList,
        .policy = policy,
      });
    }

    r.fieldTypes.add("example_pair", [](const FieldTypeContext& ctx) -> std::unique_ptr<const PluginFieldType> {
      auto scale = ctx.params.getInt("scale", 1);
      if (scale < 1) ctx.params.fail("scale", "must be at least 1");
      return std::make_unique<PairType>(scale);
    });
    r.fieldTypes.add("example_length", [](const FieldTypeContext&) -> std::unique_ptr<const PluginFieldType> {
      return std::make_unique<LengthType>();
    });

    // abs_diff(field, center): a sort key with a pruner and seed windows;
    // label_len(field, "text"): string arguments.
    r.valueFunctions.add("abs_diff", std::make_unique<::example::AbsDiffFunction>());
    r.valueFunctions.add("label_len", std::make_unique<::example::LabelLenFunction>());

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
    r.searchOps.add("domain_count", ::example::makeDomainCount);
    // Adds a "label" column holding the configured text to every emitted hit.
    r.hitDecorators.add("label", [](DecoratorContext&, const ParamReader& params) {
      struct Label : HitDecorator {
        std::string text;
        std::string_view columnName() const override { return "label"; }
        void decorate(std::span<const segdoc>, std::span<const uint32_t> rows,
                      StoredValues, std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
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
    // Reports the number, length, and first two code points of the stored values.
    for (std::string_view name : {"stored_prefix", "stored_prefix2"}) {
      r.hitDecorators.add(std::string(name), [name](DecoratorContext&, const ParamReader& params) {
        struct Prefix : HitDecorator {
          std::string_view name;
          std::string field;
          std::string_view input;

          Prefix(std::string_view name, std::string_view field) : name(name), field(field) {}
          std::string_view columnName() const override { return name; }
          void bind(std::span<const QuerySource>) override { input = field; }
          std::span<const std::string_view> storedInputs() const override { return {&input, 1}; }
          void decorate(std::span<const segdoc> docs, std::span<const uint32_t> rows,
                        StoredValues stored, std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
            auto first = docs[rows.front()];
            Signal::emit("exampleStoredDecorate", &first);
            for (uint32_t row : rows) {
              auto values = stored(0, row);
              std::string summary = std::to_string(values.size());
              for (auto value : values) {
                size_t end = 0;
                for (int i = 0; i < 2 && end < value.size(); ++i) {
                  ++end;
                  while (end < value.size() && ((uint8_t)value[end] & 0xc0) == 0x80) ++end;
                }
                summary += std::format(":{}:{}", value.size(), value.substr(0, end));
              }
              out[row].kind = api::build::arenaStr(mr, summary);
            }
          }
        };
        return std::make_shared<Prefix>(name, params.requireString("field"));
      });
    }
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
                      StoredValues, std::span<api::Val> out, std::pmr::memory_resource& mr) const override {
          for (uint32_t row : rows) {
            char* copy = (char*)mr.allocate(text.size(), alignof(char));
            std::memcpy(copy, text.data(), text.size());
            out[row].kind = std::string_view(copy, text.size());
          }
        }
      };
      return std::make_shared<Terms>();
    });
    r.http.add("GET", "/_plugins/example/ping", [](HttpPluginRequest& request, HttpPluginResponse& response) {
      request.node.pluginState<::example::NodeState>("example")->routes++;
      if (request.queryParam("throw")) throw 42;  // not a std::exception
      const std::string* echo = request.queryParam("echo");
      response.body = R"({"pong":")" + (echo ? *echo : std::string()) + R"("})";
    });
    // The same answer from a control thread and from the connection's I/O
    // thread, so the tests can tell where each route runs.
    for (auto [path, executor] : {std::pair{"/_plugins/example/control_ping", HttpRouteExecutor::CONTROL},
                                  std::pair{"/_plugins/example/io_ping", HttpRouteExecutor::IO}}) {
      r.http.add("GET", path, [](HttpPluginRequest& request, HttpPluginResponse& response) {
        request.node.pluginState<::example::NodeState>("example")->routes++;
        if (request.queryParam("throw")) throw 42;  // not a std::exception
        response.body = R"({"pong":""})";
      }, false, false, executor);
    }
    // A collection route answered by a search: POST {"ids": [...]} runs sample_docs.
    r.http.add("POST", "/collections/{collection}/_sample", [](HttpPluginRequest& request, HttpPluginResponse& response) {
      response.searchCollection = *request.pathParam("collection");
      response.searchBody = R"({"ops":{"sample":{"sample_docs":)" + std::string(request.body) + "}}}";
    });
    // A mutating collection route that writes through the in-process update
    // path: POST an /update body, get its UpdateResponse back.  A request
    // handler holds a worker while it waits, so it refuses over the node's
    // admission limit (429) rather than parking.
    r.http.add("POST", "/collections/{collection}/_example_index",
               [](HttpPluginRequest& request, HttpPluginResponse& response) {
      auto submission = std::make_unique<UpdateSubmission>();
      submission->parseJson(request.body);
      submission->request.collection = api::build::arenaStr(submission->arena, *request.pathParam("collection"));
      submission->tenant = request.tenant;
      auto finished = std::make_shared<std::promise<std::shared_ptr<UpdateResult>>>();
      auto result = finished->get_future();
      submitUpdate(request.node, std::move(submission),
                   [finished](std::shared_ptr<UpdateResult> done) { finished->set_value(std::move(done)); },
                   UpdateAdmissionPolicy::REFUSE);
      auto done = result.get();
      if (!done) throw std::runtime_error("update failed");
      // Refused before indexing: answer with that error's status.
      if (done->response.error && done->response.status == api::UpdateResponse_::Status::ERROR) {
        auto info = api::build::errorInfo(*done->response.error);
        throw ApiError(info.kind, info.code, info.message);
      }
      if (!api::write_json(done->response, response.body)) throw std::runtime_error("failed to serialize update response");
    }, true);
  }
  std::unique_ptr<luxir::PluginNodeState> createNodeState(luxir::LuxirNode& node) override {
    if (throwOnNodeStateCreation.load()) throw std::runtime_error("example node state creation failed");
    return std::make_unique<::example::NodeState>(node);
  }
};

}  // namespace

}  // namespace luxir::example

// Test hooks of the example_field_list overlay kind.
void exampleSetOverlayOpenMode(int mode) { luxir::example::overlayOpenMode.store(mode); }
void exampleFailOverlayBuilds(int count, bool expired) {
  luxir::example::overlayBuildExpired.store(expired);
  luxir::example::overlayBuildFailures.store(count);
}
void exampleSetOverlayVersion(uint32_t version) { luxir::example::overlayVersion.store(version); }
// Test hooks of the example_pair field type.
void exampleSetPairVersion(uint32_t version) { luxir::example::pairVersion.store(version); }
void exampleSetPairReadsOlder(bool reads) { luxir::example::pairReadsOlder.store(reads); }
// The text of an example_field_list overlay.
std::string exampleFieldListText(const luxir::AuxReader& reader) {
  return dynamic_cast<const luxir::example::FieldListReader&>(reader).text;
}

// For the node-construction failure test.
void exampleThrowOnNodeStateCreation(bool value) { luxir::example::ExamplePlugin::throwOnNodeStateCreation.store(value); }

LUXIR_PLUGIN(example, luxir::example::ExamplePlugin)
