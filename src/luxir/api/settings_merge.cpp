// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "settings_merge.h"
#include "settings_reflection.h"

#include <algorithm>
#include <format>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "RequestFlags.h"
#include "build.h"

namespace luxir::api {
namespace {

using Resource = std::pmr::memory_resource;

using namespace settings_detail;

template<class T>
T* copyMessage(const T& message, Resource& mr) {
  static_assert(std::is_trivially_destructible_v<T>);
  return std::construct_at((T*)mr.allocate(sizeof(T), alignof(T)), message);
}

template<class T>
void mergeMessage(T& stored, const T& sent, Resource& mr);

template<class T>
void mergePresent(T& stored, const T& sent, Resource& mr) {
  if constexpr (IsIndirect<T>::value) {
    using Message = std::remove_cvref_t<decltype(*sent)>;
    if constexpr (wholeValue<Message>) stored = sent;
    else {
      auto copy = *stored;
      mergePresent(copy, *sent, mr);
      stored = copyMessage(copy, mr);
    }
  } else if constexpr (std::is_aggregate_v<T> && !wholeValue<T>) {
    mergeMessage(stored, sent, mr);
  } else {
    stored = sent;
  }
}

// A key can occur more than once in a message from the wire; the last counts,
// in the place of the first (as in lastWins()).
template<class E, class Key, class Merge>
void mergeEntries(std::span<const E>& stored, std::span<const E> sent, Key key, Merge merge, Resource& mr) {
  if (sent.empty()) return;
  if (stored.empty()) {
    stored = sent;
    return;
  }
  std::unordered_map<std::string_view, const E*> last;
  for (const auto& entry : sent) last[key(entry)] = &entry;
  if constexpr (std::is_same_v<E, QueryBucket>) {
    if (last.size() < sent.size()) {  // no map: the parser refuses these
      stored = sent;
      return;
    }
  }
  std::span<const E> entries;
  auto* out = build::allocArray(entries, stored.size() + last.size(), mr);
  size_t size = stored.size();
  std::ranges::copy(stored, out);
  std::unordered_map<std::string_view, size_t> places;
  for (size_t i = 0; i < size; ++i) places[key(out[i])] = i;
  for (const auto& entry : sent) {
    const E* value = std::exchange(last.at(key(entry)), nullptr);
    if (!value) continue;
    auto [place, added] = places.try_emplace(key(entry), size);
    if (added) out[size++] = *value;
    else merge(out[place->second], *value);
  }
  stored = {out, size};
}

template<class T>
void mergeMember(T& stored, const T& sent, Resource& mr) {
  if constexpr (Optional<T>) {
    if (!sent.has_value()) return;
    if constexpr (IsIndirect<T>::value) {
      using Message = std::remove_cvref_t<decltype(*sent)>;
      if constexpr (!wholeValue<Message>) {
        if (stored.has_value()) {
          auto copy = *stored;
          mergeMessage(copy, *sent, mr);
          stored = copyMessage(copy, mr);
          return;
        }
      }
      stored = sent;
    } else if (stored.has_value()) {
      mergePresent(*stored, *sent, mr);
    } else {
      stored = sent;
    }
  } else if constexpr (std::is_same_v<T, std::string_view> || IsSpan<T>::value) {
    if (!sent.empty()) stored = sent;
  } else if constexpr (IsMap<T>::value) {
    typename T::base entries = stored;
    const typename T::base& input = sent;
    mergeEntries(entries, input,
        [](const auto& entry) { return entry.first; },
        [&](auto& old, const auto& entry) { mergePresent(old.second, entry.second, mr); }, mr);
    stored = entries;
  } else if constexpr (IsVariant<T>::value) {
    std::visit([&]<class Arm>(const Arm& arm) {
      if constexpr (!std::is_same_v<Arm, std::monostate>) {
        if (auto* old = std::get_if<Arm>(&stored)) mergePresent(*old, arm, mr);
        else stored = arm;
      }
    }, sent);
  } else if constexpr (zeroIsAbsent<T>) {
    if (sent != T{}) stored = sent;
  } else {
    static_assert(!std::is_arithmetic_v<T> && !std::is_enum_v<T>,
        "Search settings: bare numbers, bools and enums need presence unless zero means not given");
    static_assert(std::is_aggregate_v<T>, "Search settings: unhandled member type");
    mergePresent(stored, sent, mr);
  }
}

void mergeListQuery(TopDocs& stored, const TopDocs& sent, Resource& mr) {
  if (!sent.query) return;
  if (stored.query) {
    auto query = *stored.query;
    bool merged = visitQueryBox([&]<class Box>(std::string_view) {
      auto* old = std::get_if<Box>(&query.kind);
      auto* next = std::get_if<Box>(&sent.query->kind);
      if (!old || !next) return false;
      mergeMessage(*old, *next, mr);
      return true;
    });
    if (merged) {
      mergeMember(query.name, sent.query->name, mr);
      stored.query = copyMessage(query, mr);
      return;
    }
  }
  stored.query = sent.query;
}

// Of members that cannot be used together, the one sent takes the place of the
// stored one. Only plain alternatives belong here: whether values go together
// is for the parser, which can say what is wrong with them.
template<class T>
void clearAlternatives(T& stored, const T& sent) {
  auto either = [](auto& a, auto& b, bool sentA, bool sentB) {
    if (sentA && !sentB) b.reset();
    if (sentB && !sentA) a.reset();
  };
  if constexpr (std::is_same_v<T, TopDocs>) {
    either(stored.collapse, stored.diversify, (bool)sent.collapse, (bool)sent.diversify);
  } else if constexpr (isOneOf<T, RangeFacet, FieldFacet, QueryFacet>) {
    either(stored.count_unit, stored.count_distinct, sent.count_unit.has_value(), (bool)sent.count_distinct);
  } else if constexpr (std::is_same_v<T, Highlight>) {
    if (sent.format.value_or(Highlight::Format::TAGGED) == Highlight::Format::PARTS) {
      stored.pre_tag.reset();
      stored.post_tag.reset();
      stored.escape_html.reset();
    } else if (sent.pre_tag || sent.post_tag || sent.escape_html) {
      stored.format.reset();
    }
  } else if constexpr (std::is_same_v<T, Domain>) {
    if (sent.replay) {
      stored.to.reset();
      stored.query.reset();
      stored.apply_parent_filters.reset();
    } else if (sent.to || sent.query || sent.apply_parent_filters) {
      stored.replay.reset();
    }
  }
}

template<class T>
void mergeMessage(T& stored, const T& sent, Resource& mr) {
  if constexpr (hasOffSwitch<T>) {
    if (sent.off || stored.off) {
      stored = sent;
      return;
    }
  }
  if constexpr (std::is_same_v<T, SearchOp>) {
    if (sent.kind.index() != 0 && sent.kind.index() != stored.kind.index()) {
      stored = sent;
      return;
    }
    auto* oldPlugin = std::get_if<PluginOp>(&stored.kind);
    auto* newPlugin = std::get_if<PluginOp>(&sent.kind);
    if (oldPlugin && newPlugin && !newPlugin->name.empty() && newPlugin->name != oldPlugin->name) {
      stored = sent;
      return;
    }
    stored.flags = RequestFlags::resolve(stored.flags, sent.flags, sent.flags_set, RequestFlags::Level::OP);
    stored.flags_set |= sent.flags_set;
  }
  clearAlternatives(stored, sent);
  auto input = glz::to_tie(sent);
  members(stored, [&]<size_t I>(auto& member) {
    constexpr auto name = memberName<T, I>();
    const auto& next = glz::get<I>(input);
    if constexpr (std::is_same_v<T, SearchOp> && (name == "flags" || name == "flags_set")) {
      // Merged together above.
    } else if constexpr (hasOffSwitch<T> && name == "off") {
      // Both are on.
    } else if constexpr (std::is_same_v<T, TopDocs> && name == "query") {
      mergeListQuery(stored, sent, mr);
    } else if constexpr (isOneOf<T, TopDocs, Fusion> && name == "filter") {
      if (member.empty()) member = next;
      else if (!next.empty()) {
        auto old = member;
        auto* out = build::allocArray(member, old.size() + next.size(), mr);
        std::ranges::copy(next, std::ranges::copy(old, out).out);
      }
    } else if constexpr (std::is_same_v<T, QueryFacet> && name == "buckets") {
      mergeEntries(member, next, [](const QueryBucket& b) { return b.name; },
          [&](QueryBucket& old, const QueryBucket& b) { mergeMember(old.query, b.query, mr); }, mr);
    } else {
      mergeMember(member, next, mr);
    }
  });
}

struct Pointer {
  std::string_view text;
  std::vector<std::string> tokens;

  [[noreturn]] void fail(std::string_view reason) const {
    throw RequestError(std::format("unset pointer '{}': {}", text, reason));
  }

  explicit Pointer(std::string_view text) : text(text) {
    if (!text.starts_with('/')) fail("expected a nonempty JSON Pointer starting with '/'");
    do {
      text.remove_prefix(1);
      auto token = text.substr(0, text.find('/'));
      auto& decoded = tokens.emplace_back();
      for (size_t i = 0; i < token.size(); ++i) {
        if (token[i] != '~') decoded += token[i];
        else {
          ++i;
          if (i == token.size() || (token[i] != '0' && token[i] != '1')) fail("invalid '~' escape");
          decoded += token[i] == '0' ? '~' : '/';
        }
      }
      text.remove_prefix(token.size());
    } while (!text.empty());
  }
};

template<class T>
constexpr std::string_view messageName() {
  // GCC spells this instantiation with "T = luxir::api::Message".
  std::string_view signature = __PRETTY_FUNCTION__;
  auto name = signature.substr(signature.find("T = ") + 4);
  name = name.substr(0, name.find_first_of(";]"));
  return name.substr(name.rfind("::") + 2);
}

// Removes the member named by the token at `at`, or the entry of a map there
// that the next token names.
template<class T>
void unsetMember(T& message, const Pointer& pointer, size_t at, Resource& mr) {
  const auto& tokens = pointer.tokens;
  bool found = false;
  members(message, [&]<size_t I>(auto& member) {
    using Member = std::remove_cvref_t<decltype(member)>;
    static_assert(!IsVariant<Member>::value);
    if (tokens[at] != memberName<T, I>()) return;
    found = true;
    if (at + 1 == tokens.size()) {
      member = Member{};
      return;
    }
    if constexpr (IsMap<Member>::value) {
      if (at + 2 == tokens.size()) {
        using Entry = typename Member::value_type;
        auto named = [&](const Entry& entry) { return entry.first == tokens[at + 1]; };
        std::span<const Entry> kept;
        auto* out = build::allocArray(kept, member.size() - (size_t)std::ranges::count_if(member, named), mr);
        if (out) std::ranges::remove_copy_if(member, out, named);
        member = kept;
        return;
      }
    }
    pointer.fail("too deep. Only a member of the list or of its search box can be removed, "
                 "or one entry of a map there. Remove the whole entry and send it again");
  });
  if (!found) pointer.fail(std::format("unknown member '{}' of {}", tokens[at], messageName<T>()));
}

void unsetPath(TopDocs& list, const Pointer& pointer, Resource& mr) {
  const auto& tokens = pointer.tokens;
  if (tokens[0] != "query" || tokens.size() == 1) return unsetMember(list, pointer, 0, mr);
  bool box = tokens.size() > 2 && visitQueryBox([&]<class Box>(std::string_view name) {
    if (tokens[1] != name) return false;
    auto query = list.query ? *list.query : Query{};
    auto* stored = std::get_if<Box>(&query.kind);
    Box absent{};
    unsetMember(stored ? *stored : absent, pointer, 2, mr);
    if (stored) list.query = copyMessage(query, mr);
    return true;
  });
  if (!box) pointer.fail("only members of an instant_query or simple_query can be removed. Use \"/query\" for the whole query");
}

// Walk only the part of the tree that can contain lists. Make copies from the
// changed lists back to the root, retaining every untouched view.
class Lists {
  using Visit = std::function_ref<std::optional<TopDocs>(std::string_view, const TopDocs&)>;
  Visit visit;
  Resource* mr;
  bool shadowed;  // also visit entries whose name comes again in their map

  template<class V>
  std::optional<map_view<std::string_view, V>> map(map_view<std::string_view, V> ops) {
    using Pair = typename decltype(ops)::value_type;
    std::span<const Pair> span;
    Pair* out = nullptr;
    std::pmr::unordered_set<std::string_view> seen(mr ? mr : std::pmr::get_default_resource());
    for (size_t i = ops.size(); i-- > 0;) {
      const auto& [name, value] = ops[i];
      if (!shadowed && ops.size() > 1 && !seen.insert(name).second) continue;  // the last entry of a name counts
      std::optional<V> replacement;
      if constexpr (std::is_same_v<V, TopDocs>) {
        replacement = walk(name, value);
      } else if (auto next = walk(name, *value)) {
        replacement.emplace(copyMessage(*next, *mr));
      }
      if (!replacement) continue;
      if (!out) {
        out = build::allocArray(span, ops.size(), *mr);
        std::ranges::copy(ops, out);
      }
      out[i].second = *replacement;
    }
    if (!out) return std::nullopt;
    return map_view<std::string_view, V>(span);
  }

  template<class T>
  std::optional<T> walk(std::string_view name, const T& node) {
    std::optional<T> copy;
    auto put = [&](auto member, auto next) {
      if (!next) return;
      if (!copy) copy = node;
      (*copy).*member = *next;
    };
    if constexpr (std::is_same_v<T, SearchOp>) {
      std::visit([&](const auto& arm) { put(&T::kind, walk(name, arm)); }, node.kind);
    } else {
      if constexpr (requires { node.ops; }) put(&T::ops, map(node.ops));
      if constexpr (requires { node.row_ops; }) put(&T::row_ops, map(node.row_ops));
      if constexpr (std::is_same_v<T, Fusion>) put(&T::sources, map(node.sources));
      if constexpr (requires { node.collapse; }) put(&T::collapse, collapse(name, node.collapse));
      if constexpr (requires { node.count_distinct; }) put(&T::count_distinct, collapse(name, node.count_distinct));
      if constexpr (std::is_same_v<T, TopDocs>) {
        if (auto resolved = visit(name, copy ? *copy : node)) copy = *resolved;
      }
    }
    return copy;
  }

  std::optional<hpp_proto::optional_indirect_view<Collapse>> collapse(
      std::string_view name, hpp_proto::optional_indirect_view<Collapse> spec) {
    if (spec) {
      if (auto copy = walk(name, *spec)) return hpp_proto::optional_indirect_view<Collapse>(copyMessage(*copy, *mr));
    }
    return std::nullopt;
  }

public:
  Lists(Visit visit, Resource* mr = nullptr, bool shadowed = false) : visit(visit), mr(mr), shadowed(shadowed) {}
  SearchOps run(SearchOps ops) { return map(ops).value_or(ops); }
  std::optional<TopDocs> run(const TopDocs& list) { return walk({}, list); }
};

} // namespace

void unsetMembers(TopDocs& stored, std::span<const std::string_view> pointers, Resource& mr) {
  for (auto pointer : pointers) unsetPath(stored, Pointer(pointer), mr);
}

void mergeSettings(TopDocs& stored, const TopDocs& request, Resource& mr) {
  mergeMessage(stored, request, mr);
  stored.settings = {};
  stored.unset = {};
}

void checkStoredSettings(const TopDocs& stored) {
  if (stored.offset.has_value()) throw RequestError("offset belongs in the search request.");
  if (!stored.pins.empty()) throw RequestError("pins belong in the search request.");
  if (stored.explain_pins.has_value()) throw RequestError("explain_pins belongs in the search request.");
  auto check = [&](std::string_view, const TopDocs& list) -> std::optional<TopDocs> {
    if (!list.settings.empty()) throw RequestError("settings belongs in the search request.");
    if (!list.unset.empty()) throw RequestError("unset belongs in the search request.");
    return std::nullopt;
  };
  Lists(check).run(stored);
  if (stored.query) visitQueryBox([&]<class Box>(std::string_view) {
    auto* box = std::get_if<Box>(&stored.query->kind);
    if (!box) return false;
    if (box->q) throw RequestError("q belongs in the search request.");
    if constexpr (std::is_same_v<Box, InstantQuery>) {
      if (box->caret) throw RequestError("caret belongs in the search request.");
    }
    return true;
  });
}

void sampleSettingsQueries(TopDocs& stored, bool addRootBox, Resource& mr) {
  static constexpr auto FIELD = [] {
    InstantField field{};
    field.field = "id";
    return field;
  }();
  auto sample = [&](std::string_view, const TopDocs& list) -> std::optional<TopDocs> {
    if (!list.query) return std::nullopt;
    Query query = *list.query;
    bool sampled = visitQueryBox([&]<class Box>(std::string_view) {
      auto* box = std::get_if<Box>(&query.kind);
      if (!box || box->q) return false;
      box->q = "a b";
      return true;
    });
    if (!sampled) return std::nullopt;
    auto copy = list;
    copy.query = copyMessage(query, mr);
    return copy;
  };
  if (addRootBox && !stored.query) {
    Query query;
    auto& box = query.kind.emplace<InstantQuery>();
    box.q = "a b";
    box.fields = std::span(&FIELD, 1);
    stored.query = copyMessage(query, mr);
  }
  if (auto sampled = Lists(sample, &mr).run(stored)) stored = *sampled;
}

bool sameSettings(const TopDocs& first, const TopDocs& second) { return equalContent(first, second); }
bool sameSettings(const Synonyms& first, const Synonyms& second) { return equalContent(first, second); }

std::array<std::string_view, 3> namedSettings(SearchOps ops) {
  std::array<std::string_view, 3> names{};
  size_t size = 0;
  auto check = [&](std::string_view, const TopDocs& list) -> std::optional<TopDocs> {
    if (size < names.size() && !list.settings.empty()
        && std::find(names.begin(), names.begin() + size, list.settings) == names.begin() + size) {
      names[size++] = list.settings;
    }
    return std::nullopt;
  };
  Lists(check).run(ops);
  return names;
}

SearchOps resolveSettings(SearchOps ops, SettingsLookup lookup, Resource& mr) {
  bool used = false;
  auto look = [&](std::string_view, const TopDocs& list) -> std::optional<TopDocs> {
    used |= !list.settings.empty() || !list.unset.empty();
    return std::nullopt;
  };
  Lists(look, nullptr, true).run(ops);
  if (!used) return ops;
  auto resolve = [&](std::string_view name, const TopDocs& sent) -> std::optional<TopDocs> {
    if (sent.settings.empty()) {
      if (!sent.unset.empty()) throw RequestError(std::format("List '{}': unset requires settings", name));
      return std::nullopt;
    }
    TopDocs stored;
    lookup(name, sent.settings, stored);
    unsetMembers(stored, sent.unset, mr);
    mergeSettings(stored, sent, mr);
    return stored;
  };
  return Lists(resolve, &mr).run(ops);
}

} // namespace luxir::api
