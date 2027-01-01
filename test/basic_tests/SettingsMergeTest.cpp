// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>

#include "luxir/api/build.h"
#include "luxir/api/padded_input.h"
#include "luxir/api/RequestFlags.h"
#include "luxir/api/settings_merge.h"
#include "luxir/api/settings_reflection.h"
#include "luxir/util/ApiError.h"

namespace luxir::test {
namespace {

TEST(SettingsMergeTest, mergeAndRoundTrip) {
  constexpr struct {
    std::string_view stored, sent, expected;
  } cases[] = {
      {R"json({"offset":8,"get_scores":true,"batch_size":4,"limit":5,"fields":["id"],"document_format":"rows"})json",
       R"json({"settings":"shop","offset":0,"get_scores":false,"batch_size":0,"fields":["title"],"document_format":"default"})json",
       R"json({"offset":0,"get_scores":false,"batch_size":0,"limit":5,"fields":["title"],"document_format":"default"})json"},
      {R"json({"filter":["stock:true"],"ops":{"f":{"fusion":{"filter":["enabled:true"],
        "sources":{"a":{"filter":["color:red"],"limit":5}},"weights":{"a":2,"b":3},
        "offset":4,"get_scores":true,"batch_size":1,"explain_sources":true,
        "linear":{"normalization":"none","combination":"maximum","missing":"skip",
                  "per_source":{"a":{"normalization":"none"},"b":{"normalization":"l2"}}}}}}})json",
       R"json({"filter":["price:<9"],"ops":{"f":{"fusion":{"filter":["price:>0"],
        "sources":{"a":{"filter":["type:car"]},"b":{"limit":2}},"weights":{"a":0,"c":1},
        "offset":0,"get_scores":false,"batch_size":0,"explain_sources":false,
        "linear":{"normalization":"min_max","combination":"sum","missing":"zero",
                  "per_source":{"a":{"normalization":"min_max"}}}}}}})json",
       R"json({"filter":["stock:true","price:<9"],"ops":{"f":{"fusion":{"filter":["enabled:true","price:>0"],
        "sources":{"a":{"filter":["color:red","type:car"],"limit":5},"b":{"limit":2}},"weights":{"a":0,"b":3,"c":1},
        "offset":0,"get_scores":false,"batch_size":0,"explain_sources":false,
        "linear":{"normalization":"min_max","combination":"sum","missing":"zero",
                  "per_source":{"a":{"normalization":"min_max"},"b":{"normalization":"l2"}}}}}}})json"},
      {R"json({"collapse":{"field":"k","missing":"group","get_count":true},
           "diversify":{"field":"k","missing":"drop","max_per_key":2},
           "highlight":{"format":"parts","query":{"simple_query":{"fields":["title"]}}},"matched_queries":{"scores":true}})json",
       R"json({"collapse":{"missing":"expand","get_count":false},"diversify":{"missing":"expand"},
           "highlight":{"format":"tagged","query":{"simple_query":{"q":"red"}}},"matched_queries":{"scores":false}})json",
       R"json({"collapse":{"field":"k","missing":"expand","get_count":false},
           "diversify":{"field":"k","missing":"expand","max_per_key":2},
           "highlight":{"format":"tagged","query":{"simple_query":{"q":"red"}}},"matched_queries":{"scores":false}})json"},
      {R"json({"ops":{"brand":{"field_facet":{"field":"brand","limit":8,"selected":["hp"],"missing":true,
              "sum_other_counts":true,"selection_mode":"all","term_filter":{"prefix":"h","partition":1,"num_partitions":2}}}}})json",
       R"json({"ops":{"brand":{"field_facet":{"limit":0,"selected":[],"missing":false,"sum_other_counts":false,
              "selection_mode":"any","term_filter":{"partition":0,"num_partitions":0}}}}})json",
       R"json({"ops":{"brand":{"field_facet":{"field":"brand","limit":0,"selected":[],"missing":false,"sum_other_counts":false,
              "selection_mode":"any","term_filter":{"prefix":"h","partition":0,"num_partitions":0}}}}})json"},
      {R"json({"ops":{"r":{"range_facet":{"field":"date","missing":true,"bounds":"data","selection_mode":"all",
                                     "calendar_gap":{"n":2,"unit":"year"}}}}})json",
       R"json({"ops":{"r":{"range_facet":{"missing":false,"bounds":"explicit","selection_mode":"any",
                                     "calendar_gap":{"unit":"month"}}}}})json",
       R"json({"ops":{"r":{"range_facet":{"field":"date","missing":false,"bounds":"explicit","selection_mode":"any",
                                     "calendar_gap":{"unit":"month"}}}}})json"},
      {R"json({"ops":{"q":{"query_facet":{"buckets":{"a":"k:a","b":"k:b"},"selection_mode":"all"}}}})json",
       R"json({"ops":{"q":{"query_facet":{"buckets":{"b":{"all":true},"c":"k:c"},"selection_mode":"any"}}}})json",
       R"json({"ops":{"q":{"query_facet":{"buckets":{"a":"k:a","b":{"all":true},"c":"k:c"},"selection_mode":"any"}}}})json"},
      {R"json({"ops":{"q":{"query_facet":{"buckets":{"a":"k:a"},"selected":"a","selection_mode":"all"}}}})json",
       R"json({"ops":{"q":{"query_facet":{"selection_mode":"any"}}}})json",
       R"json({"ops":{"q":{"query_facet":{"buckets":{"a":"k:a"},"selected":"a","selection_mode":"any"}}}})json"},
      {R"json({"query":{"name":"box","instant_query":{"fields":["title"],"synonyms":["shop"],"optional_between":["and"],
           "typos":[3,6],"relax":{"max_missing":2},"prefix":{"length_weight":0.4},"proximity":{"weight":0.5}}}})json",
       R"json({"query":{"instant_query":{"q":"red","synonyms":[],"optional_between":[],"typos":false,
                                    "relax":false,"prefix":false,"proximity":false}}})json",
       R"json({"query":{"name":"box","instant_query":{"fields":["title"],"q":"red","synonyms":[],"optional_between":[],
            "typos":false,"relax":false,"prefix":false,"proximity":false}}})json"},
      {R"json({"query":{"instant_query":{"typos":false}}})json",
       R"json({"query":{"instant_query":{"typos":true}}})json",
       R"json({"query":{"instant_query":{"typos":true}}})json"},
      {R"json({"query":{"instant_query":{"typos":false,"relax":false}}})json",
       R"json({"query":{"instant_query":{"typos":[2,4],"relax":true}}})json",
       R"json({"query":{"instant_query":{"typos":[2,4],"relax":true}}})json"},
      {R"json({"query":{"instant_query":{"typos":[2,4],"prefix":{"typos":"whole","length_weight":0.4},
                                    "relax":{"max_missing":2,"drop":"last"}}}})json",
       R"json({"query":{"instant_query":{"typos":true,"prefix":{"length_weight":"adaptive"},"relax":{"max_missing":0}}}})json",
       R"json({"query":{"instant_query":{"typos":[2,4],"prefix":{"typos":"whole","length_weight":"adaptive"},
                                    "relax":{"max_missing":0,"drop":"last"}}}})json"},
      {R"json({"query":{"simple_query":{"fields":["title"],"min_match":2,"operator":"and",
                                    "qualifiers":{"brand":{"filter":true,"fields":["brand_s"]}}}}})json",
       R"json({"query":{"simple_query":{"q":"red","min_match":0,"operator":"or","qualifiers":{"brand":{"filter":false}}}}})json",
       R"json({"query":{"simple_query":{"q":"red","fields":["title"],"min_match":0,"operator":"or",
                                    "qualifiers":{"brand":{"filter":false,"fields":["brand_s"]}}}}})json"},
      {R"json({"query":{"name":"old","boolean":{"prohibited":["kind:x"]}}})json",
       R"json({"query":{"instant_query":{"q":"red"}}})json",
       R"json({"query":{"instant_query":{"q":"red"}}})json"},
      {R"json({"query":{"instant_query":{"fields":["title"]}}})json",
       R"json({"query":{"simple_query":{"q":"red"}}})json",
       R"json({"query":{"simple_query":{"q":"red"}}})json"},
      {R"json({"ops":{"x":{"expr_op":"count","domain":{"query":{"simple_query":{"fields":["title"]}},
           "filter":["k:a"],"apply_parent_filters":true,"to":"rows"}}}})json",
       R"json({"ops":{"x":{"domain":{"query":{"simple_query":{"q":"red"}},"filter":["k:b"],
           "apply_parent_filters":false}}}})json",
       R"json({"ops":{"x":{"expr_op":"count","domain":{"query":{"simple_query":{"q":"red"}},
           "filter":["k:b"],"apply_parent_filters":false,"to":"rows"}}}})json"},
      {R"json({"ops":{"x":{"domain":{"to":"item"},"plugin":{"name":"a","params":{"x":1},"ops":{"one":"sum(n)"}}},
                   "y":{"field_facet":{"field":"old"},"flags":["estimate_count"]}}})json",
       R"json({"ops":{"x":{"plugin":{"name":"b","params":{"y":2}}},"y":{"expr_op":"sum(n)"}}})json",
       R"json({"ops":{"x":{"plugin":{"name":"b","params":{"y":2}}},"y":{"expr_op":"sum(n)"}}})json"},
      {R"json({"ops":{"x":{"plugin":{"name":"a","params":{"a":{"x":1},"b":{"x":1},"c":true}}}}})json",
       R"json({"ops":{"x":{"plugin":{"name":"a","params":{"b":{"y":2},"d":false}}}}})json",
       R"json({"ops":{"x":{"plugin":{"name":"a","params":{"a":{"x":1},"b":{"y":2},"c":true,"d":false}}}}})json"},
      {R"json({"query":{"instant_query":{"q":"red","analyzer":"word","fields":["a"]}},
               "highlight":{"format":"parts"},"diversify":{"field":"a","max_per_key":2}})json",
       R"json({"query":{"instant_query":{"q":"","analyzer":""}},"highlight":{"escape_html":false},"collapse":"a"})json",
       R"json({"query":{"instant_query":{"q":"","analyzer":"","fields":["a"]}},
               "highlight":{"escape_html":false},"collapse":"a"})json"},
      {R"json({"highlight":{"pre_tag":"<b>","post_tag":"</b>","escape_html":false},
               "collapse":{"field":"a","missing":"group","get_count":true}})json",
       R"json({"highlight":{"format":"parts"},"collapse":"b"})json",
       R"json({"highlight":{"format":"parts"},"collapse":{"field":"b","missing":"group","get_count":true}})json"},
      {R"json({"ops":{"f":{"field_facet":{"field":"brand","count_distinct":{"field":"id"}}},"x":{"domain":{"replay":"box"},"expr_op":"sum(n)"}}})json",
       R"json({"ops":{"f":{"field_facet":{"count_unit":"docs"}},"x":{"domain":{"to":"item"}}}})json",
       R"json({"ops":{"f":{"field_facet":{"field":"brand","count_unit":"docs"}},"x":{"domain":{"to":"item"},"expr_op":"sum(n)"}}})json"},
      {R"json({"ops":{"x":{"flags":["date_ms","estimate_count","decimal_scaled"],"expr_op":"sum(n)"}}})json",
       R"json({"ops":{"x":{"flags":["date_native","no_decimal_scaled"]}}})json",
       R"json({"ops":{"x":{"flags":["date_native","estimate_count","no_decimal_scaled"],"expr_op":"sum(n)"}}})json"},
      {R"json({"sort":["id"],"fields":["id"],"filter":["keep:true"],"ops":{"x":"sum(n)",
            "f":{"field_facet":{"field":"brand","limit":8}},"x/y~":"sum(n)","k":"sum(k)"},
            "query":{"instant_query":{"fields":["title"],"operator":"and","relax":false,
                                      "qualifiers":{"brand":{"fields":["brand_s"]},"size":{"filter":true}}}}})json",
       R"json({"settings":"shop","unset":["/sort","/ops/x","/ops/f","/ops/x~1y~0","/ops/absent","/collapse",
               "/query/instant_query/operator","/query/instant_query/relax","/query/instant_query/qualifiers/brand",
               "/query/simple_query/typos"],"fields":[],"ops":{"f":{"field_facet":{"field":"color"}}}})json",
       R"json({"fields":["id"],"filter":["keep:true"],"ops":{"k":"sum(k)","f":{"field_facet":{"field":"color"}}},
            "query":{"instant_query":{"fields":["title"],"qualifiers":{"size":{"filter":true}}}}})json"},
      {R"json({"ops":{"x":{"composite_facet":{"sources":[{"field":"p","missing_bucket":true,"order":"desc"}],"limit":10}}}})json",
       R"json({"ops":{"x":{"composite_facet":{"sources":[{"field":"q","missing_bucket":false,"order":"unknown"}]}}}})json",
       R"json({"ops":{"x":{"composite_facet":{"sources":[{"field":"q","missing_bucket":false,"order":"unknown"}],"limit":10}}}})json"},
  };
  for (const auto& [stored, sent, expected] : cases) {
    SCOPED_TRACE(sent);
    std::pmr::monotonic_buffer_resource arena;
    api::TopDocs base, overlay, wanted, roundTrip;
    std::string error, actualJson, expectedJson, roundTripJson, originalJson, retainedJson;
    ASSERT_TRUE(api::read_json(base, stored, arena, &error)) << error;
    ASSERT_TRUE(api::read_json(overlay, sent, arena, &error)) << error;
    ASSERT_TRUE(api::read_json(wanted, expected, arena, &error)) << error;
    const auto original = base;
    ASSERT_TRUE(api::write_json(original, originalJson));
    api::unsetMembers(base, overlay.unset, arena);
    api::mergeSettings(base, overlay, arena);
    ASSERT_TRUE(api::write_json(base, actualJson));
    ASSERT_TRUE(api::write_json(wanted, expectedJson));
    EXPECT_EQ(expectedJson, actualJson);
    ASSERT_TRUE(api::read_json(roundTrip, actualJson, arena, &error)) << error;
    ASSERT_TRUE(api::write_json(roundTrip, roundTripJson));
    EXPECT_EQ(expectedJson, roundTripJson);
    std::vector<std::byte> expectedWire, roundTripWire;
    ASSERT_TRUE(api::encode(wanted, expectedWire));
    ASSERT_TRUE(api::encode(roundTrip, roundTripWire));
    EXPECT_EQ(expectedWire, roundTripWire);
    ASSERT_TRUE(api::write_json(original, retainedJson));
    EXPECT_EQ(originalJson, retainedJson);
    if (sent == cases[0].sent) {
      EXPECT_EQ(0, roundTrip.offset.value_or(-1));
      EXPECT_EQ(0, roundTrip.batch_size.value_or(-1));
      EXPECT_FALSE(roundTrip.get_scores.value_or(true));
    }
  }
}

using namespace api::settings_detail;

class Samples {
  static constexpr std::string_view keys[] = {"a", "b", "c"};
  std::minstd_rand rng;
  std::pmr::memory_resource& mr;

public:
  Samples(unsigned seed, std::pmr::memory_resource& mr) : rng(seed), mr(mr) {}
  template<class T>
  T make(int depth = 8) {
    T out{};
    if constexpr (std::is_same_v<T, api::Val>) {
      switch (rng() % 4) {
        case 0: out.kind = (int64_t)(rng() % 8); break;
        case 1: out.kind = keys[rng() % 3]; break;
        case 2: out.kind = bool(rng() % 2); break;
        default: out.kind = api::ArrVal{}; break;
      }
    } else if constexpr (std::is_same_v<T, api::Query>) {
      if (depth <= 0) out.kind = true;
      else switch (rng() % 3) {
        case 0: out.kind = make<api::InstantQuery>(depth - 1); break;
        case 1: out.kind = make<api::SimpleQuery>(depth - 1); break;
        default: out.kind = make<api::ExprQuery>(depth - 1); break;
      }
      out.name = make<decltype(out.name)>(depth);
    } else if constexpr (std::is_same_v<T, api::SynonymEntry>) {
      out.kind = keys[rng() % 3];
    } else if constexpr (isOneOf<T, api::PrefixLengthWeight, api::RelaxThreshold>) {
      out.kind = true;
    } else if constexpr (std::is_same_v<T, std::string_view>) {
      if (rng() % 2) out = keys[rng() % 3];
    } else if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T>) {
      out = (T)(rng() % 2);
    } else if constexpr (IsIndirect<T>::value) {
      if (!Optional<T> || (depth > 0 && rng() % 3)) {
        using E = typename T::value_type;
        auto* value = api::build::allocMessage<E>(mr);
        *value = make<E>(depth - 1);
        out = value;
      }
    } else if constexpr (Optional<T>) {
      if (depth > 0 && rng() % 3) out = make<typename T::value_type>(depth - 1);
    } else if constexpr (IsSpan<T>::value || IsMap<T>::value) {
      using E = typename T::value_type;
      if (depth <= 0 || rng() % 3 == 0) return out;
      std::span<const E> span;
      size_t size = 1 + rng() % 2;
      auto* items = api::build::allocArray(span, size, mr);
      size_t start = rng() % 2;
      for (size_t i = 0; i < size; ++i) {
        if constexpr (IsMap<T>::value) items[i] = {keys[start + i], make<typename E::second_type>(depth - 1)};
        else {
          items[i] = make<E>(depth - 1);
          if constexpr (std::is_same_v<E, api::QueryBucket>) items[i].name = keys[start + i];
        }
      }
      out = span;
    } else if constexpr (IsVariant<T>::value) {
      if (depth <= 0) return out;
      size_t pick = 1 + rng() % (std::variant_size_v<T> - 1);
      [&]<size_t... I>(std::index_sequence<I...>) {
        ((pick == I + 1 ? (void)out.template emplace<I + 1>(make<std::variant_alternative_t<I + 1, T>>(depth - 1))
                        : void()), ...);
      }(std::make_index_sequence<std::variant_size_v<T> - 1>{});
    } else if constexpr (std::is_aggregate_v<T>) {
      if (depth < 0) return out;
      members(out, [&]<size_t I>(auto& member) {
        constexpr auto name = memberName<T, I>();
        if constexpr (!(std::is_same_v<T, api::TopDocs> && (name == "settings" || name == "unset"))
                   && !(std::is_same_v<T, api::SearchOp> && (name == "flags" || name == "flags_set"))) {
          member = make<std::remove_cvref_t<decltype(member)>>(depth);
        }
      });
      if constexpr (std::is_same_v<T, api::Filter>) {
        if (!out.query) out.query = api::build::allocMessage<api::Query>(mr);
      } else if constexpr (std::is_same_v<T, api::SearchOp>) {
        if (rng() % 2) {
          out.flags_set = RequestFlags::DATE_MASK;
          out.flags = rng() % 4;
        }
      }
    }
    return out;
  }
};

template<class T>
bool includes(const T& merged, const T& sent) {
  if constexpr (Optional<T>) {
    if (!sent.has_value()) return true;
    if (!merged.has_value()) return false;
    using E = std::remove_cvref_t<decltype(*sent)>;
    if constexpr (std::is_aggregate_v<E>) return includes(*merged, *sent);
    else return equalContent(*merged, *sent);
  } else if constexpr (IsIndirect<T>::value) {
    return includes(*merged, *sent);
  } else if constexpr (IsMap<T>::value) {
    for (const auto& [name, value] : sent) {
      const auto* other = merged.find(name);
      if (!other || !includes(*other, value)) return false;
    }
    return true;
  } else if constexpr (IsSpan<T>::value || std::is_same_v<T, std::string_view>) {
    return sent.empty() || equalContent(merged, sent);
  } else if constexpr (IsVariant<T>::value) {
    return sent.index() == 0 || (sent.index() == merged.index() && std::visit([&]<class Arm>(const Arm& value) {
      return includes(std::get<Arm>(merged), value);
    }, sent));
  } else if constexpr (std::is_aggregate_v<T> && !std::is_same_v<T, std::monostate> && (!wholeValue<T> || std::is_same_v<T, api::Query>)) {
    bool ok = true;
    auto output = glz::to_tie(merged);
    members(sent, [&]<size_t I>(const auto& value) {
      constexpr auto name = memberName<T, I>();
      const auto& got = glz::get<I>(output);
      if constexpr (std::is_same_v<T, api::SearchOp> && name == "flags") {
        ok &= (got & sent.flags_set) == (value & sent.flags_set);
      } else if constexpr (std::is_same_v<T, api::SearchOp> && name == "flags_set") {
        ok &= (got & value) == value;
      } else if constexpr (isOneOf<T, api::TopDocs, api::Fusion> && name == "filter") {
        ok &= got.size() >= value.size() && equalContent(got.last(value.size()), value);
      } else if constexpr (std::is_same_v<T, api::QueryFacet> && name == "buckets") {
        for (const auto& bucket : value) {
          auto other = std::ranges::find(got, bucket.name, &api::QueryBucket::name);
          ok &= other != got.end() && includes(other->query, bucket.query);
        }
      } else ok &= includes(got, value);
    });
    return ok;
  } else {
    if constexpr (zeroIsAbsent<T>) return sent == T{} || equalContent(merged, sent);
    else return equalContent(merged, sent);
  }
}

TEST(SettingsMergeTest, reflectedMergeAndCodecProperties) {
  for (unsigned seed = 1; seed <= 48; ++seed) {
    SCOPED_TRACE(seed);
    std::pmr::monotonic_buffer_resource arena;
    Samples samples(seed, arena);
    auto stored = samples.make<api::TopDocs>(), sent = samples.make<api::TopDocs>();
    auto unchanged = stored;
    api::TopDocs copied;
    api::mergeSettings(unchanged, {}, arena);
    api::mergeSettings(copied, sent, arena);
    auto sameWire = [](const api::TopDocs& first, const api::TopDocs& second) {
      std::vector<std::byte> a, b;
      ASSERT_TRUE(api::encode(first, a));
      ASSERT_TRUE(api::encode(second, b));
      EXPECT_EQ(a, b);
    };
    sameWire(stored, unchanged);
    sameWire(sent, copied);
    auto merged = stored;
    api::mergeSettings(merged, sent, arena);
    EXPECT_TRUE(includes(merged, sent));
    for (const auto* value : {&stored, &sent, &merged}) {
      std::vector<std::byte> expected, actual;
      ASSERT_TRUE(api::encode(*value, expected));
      api::TopDocs jsonCopy, binaryCopy;
      std::string json, error;
      ASSERT_TRUE(api::write_json(*value, json));
      ASSERT_TRUE(api::read_json(jsonCopy, json, arena, &error)) << error << "\n" << json;
      ASSERT_TRUE(api::encode(jsonCopy, actual));
      EXPECT_EQ(expected, actual) << json;
      actual.clear();
      ASSERT_TRUE(api::decode(binaryCopy, api::copyToPaddedInput(expected, arena), arena));
      ASSERT_TRUE(api::encode(binaryCopy, actual));
      EXPECT_EQ(expected, actual);
    }
  }
}

TEST(SettingsMergeTest, checksPointerTypesEvenWhenAbsent) {
  constexpr std::pair<std::string_view, std::string_view> cases[] = {
      {"", "starting with '/'"},
      {"filter", "starting with '/'"},
      {"/ops/bad~2name", "invalid '~' escape"},
      {"/unknown", "unknown member 'unknown' of TopDocs"},
      {"/query/instant_query/unknown", "unknown member 'unknown' of InstantQuery"},
      {"/filter/0", "too deep"},
      {"/highlight/format", "too deep"},
      {"/ops/absent/field_facet", "too deep"},
      {"/query/instant_query/typos/lengths", "too deep"},
      {"/query/instant_query", "Use \"/query\""},
      {"/query/boolean/prohibited", "Use \"/query\""},
  };
  for (const auto& [pointer, expected] : cases) {
    SCOPED_TRACE(pointer);
    std::pmr::monotonic_buffer_resource arena;
    api::TopDocs list;
    try {
      api::unsetMembers(list, std::span(&pointer, 1), arena);
      ADD_FAILURE() << "accepted an invalid pointer";
    } catch (const RequestError& e) {
      auto message = std::string_view(e.what());
      EXPECT_TRUE(message.contains(std::string("'") + std::string(pointer) + "'")) << message;
      EXPECT_TRUE(message.contains(expected)) << message;
    }
  }
}

TEST(SettingsMergeTest, wireDuplicatesCountOnce) {
  std::pmr::monotonic_buffer_resource arena;
  api::TopDocs stored, sent, wanted;
  ASSERT_TRUE(api::read_json(stored, R"({"ops":{"r":{"top_docs":{"limit":5}},"s":{"top_docs":{"limit":1}}}})", arena));
  api::SearchOp first, second;
  ASSERT_TRUE(api::read_json(first, R"({"top_docs":{"filter":["id:a"]}})", arena));
  ASSERT_TRUE(api::read_json(second, R"({"top_docs":{"fields":["id"]}})", arena));
  std::pair<std::string_view, hpp_proto::indirect_view<api::SearchOp>> ops[] = {{"r", &first}, {"r", &second}};
  sent.ops = std::span<const std::remove_cvref_t<decltype(ops[0])>>(ops);
  api::mergeSettings(stored, sent, arena);
  std::string actual;
  ASSERT_TRUE(api::write_json(stored, actual));
  ASSERT_TRUE(api::read_json(wanted, R"({"ops":{"r":{"top_docs":{"limit":5,"fields":["id"]}},"s":{"top_docs":{"limit":1}}}})", arena));
  std::string expected;
  ASSERT_TRUE(api::write_json(wanted, expected));
  EXPECT_EQ(expected, actual);

  first = {};
  first.kind.emplace<api::TopDocs>().settings = "none";
  auto lookup = [](std::string_view, std::string_view, api::TopDocs&) { FAIL() << "resolved an entry that does not count"; };
  EXPECT_EQ(2u, api::resolveSettings(sent.ops, lookup, arena).size());
}

} // namespace
} // namespace luxir::test
