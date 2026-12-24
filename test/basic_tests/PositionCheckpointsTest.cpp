// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <random>

#include "luxir/analysis/AnalysisRegistry.h"
#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/schema/Schema.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// A stateless plugin that changes spans. The default factory must exclude it.
class TrimFilter : public TokenFilter {
public:
  using TokenFilter::TokenFilter;
  bool incrementToken() override {
    if (!source().incrementToken()) return false;
    if (token.text.size() > 1) {
      token.text.remove_prefix(1);
      token.setOffset(token.startOffset + 1, token.endOffset);
    }
    return true;
  }
};

const AnalysisRegistry& registry() {
  static const auto registry = [] {
    auto reg = std::make_unique<AnalysisRegistry>();
    reg->addFilter("trim", [](const api::AnalyzerComponent&) -> std::unique_ptr<TokenFilterFactory> {
      struct Factory : TokenFilterFactory {
        std::unique_ptr<TokenStream> create(std::unique_ptr<TokenStream> source) const override {
          return std::make_unique<TrimFilter>(std::move(source));
        }
      };
      auto factory = std::make_unique<Factory>();
      factory->name = "trim";
      return factory;
    });
    return reg;
  }();
  return *registry;
}

std::unique_ptr<TokenChain> chain(std::string_view json) {
  std::pmr::monotonic_buffer_resource arena;
  api::AnalyzerDef def;
  std::string error;
  if (!api::read_json(def, json, arena, &error)) throw std::runtime_error(error);
  return Analyzer::compile(def, registry())->createChain();
}

constexpr std::string_view STOP = R"({"name":"stop","params":{"words":["the","a","of","and","to"]}})";

std::string chainJson(std::string_view head, std::string_view filters) {
  return "{\"tokenizer\":\"" + std::string(head) + "\",\"filters\":[" + std::string(filters) + "]}";
}

std::string repeat(std::string_view part, size_t n) {
  std::string out;
  out.reserve(part.size() * n);
  for (size_t i = 0; i < n; ++i) out += part;
  return out;
}

std::string text(uint32_t seed, size_t words) {
  constexpr std::string_view pieces[] = {
    "the", "a", "of", "and", "to", "The", "OLD", "Running", "runner's", "can't", "U.S.A.", "3.14", "1,000",
    "e-mail", "foo_bar", "caf\xc3\xa9", "Cafe\xcc\x81", "\xef\xac\x81" "ne", "\xcc\x81", "--", "...",
    "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "Stra\xc3\x9f" "e", "\xd0\xbc\xd0\xb8\xd1\x80",
    "\xd7\x90'\xd7\x91", "\xd7\x90\"\xd7\x91", "\xd7\x90'", "'s", "\xe0\xb8\x81\xe0\xb8\xb2"};
  constexpr std::string_view spaces[] = {" ", " ", " ", "\n", "\t", "\r\n", ", ", ". ", ""};
  std::mt19937 rng(seed);
  std::string out;
  for (size_t i = 0; i < words; ++i) {
    out += pieces[rng() % std::size(pieces)];
    out += spaces[rng() % std::size(spaces)];
  }
  return out;
}

std::string record(TokenChain& chain, std::span<const std::string_view> values) {
  CheckpointRecorder recorder;
  TextTokenWalk walk(chain.tokenLocal && recorder.start(values) ? &recorder : nullptr);
  for (auto value : values) walk.value(chain, value, TermPolicy::TRUNCATE, "text", [](auto, auto) {});
  std::string bytes;
  if (walk.recordedCheckpoints()) recorder.encode(bytes);
  return bytes;
}

struct Tok {
  uint32_t value;
  int32_t position;
  int start, end;
  std::string text;
  bool operator==(const Tok&) const = default;
};

std::ostream& operator<<(std::ostream& os, const Tok& t) {
  return os << "{v" << t.value << " p" << t.position << " [" << t.start << "," << t.end << ") '" << t.text << "'}";
}

std::vector<Tok> drain(FieldTokenStream& stream) {
  std::vector<Tok> out;
  while (stream.next())
    out.push_back({stream.value, stream.position, stream.startOffset, stream.endOffset, std::string(stream.token().text)});
  return out;
}

std::vector<Tok> fullWalk(TokenChain& chain, std::span<const std::string_view> values) {
  FieldTokenStream stream(chain, values);
  stream.start();
  return drain(stream);
}

// Each bucket yields the full walk's tokens at its positions.
void expectBuckets(TokenChain& chain, std::span<const std::string_view> values, std::string_view entry) {
  auto full = fullWalk(chain, values);
  ASSERT_FALSE(full.empty());
  auto checkpoints = PositionCheckpoints::open(entry, values).value();
  std::vector<PositionCheckpoints::Bucket> buckets;
  for (int32_t p = 0; p <= full.back().position;) {
    auto bucket = checkpoints.bucketAt(p);
    if (bucket) {
      ASSERT_EQ(p, bucket->start);
      ASSERT_EQ(bucket, checkpoints.bucketAt(bucket->end - 1));
      buckets.push_back(*bucket);
    }
    p = bucket ? bucket->end : p + 1;
  }
  std::ranges::shuffle(buckets, std::mt19937(7));
  FieldTokenStream stream(chain, values);
  size_t found = 0;
  for (const auto& bucket : buckets) {
    SCOPED_TRACE(::testing::Message() << bucket.start << ".." << bucket.end);
    auto at = [&](int32_t position) { return std::ranges::lower_bound(full, position, {}, &Tok::position); };
    std::vector<Tok> expected(at(bucket.start), at(bucket.end));
    stream.seek(bucket);
    auto tokens = drain(stream);
    EXPECT_FALSE(stream.next());
    if (!tokens.empty() && !expected.empty()) {
      // Holes at the start of the bucket make every position in it low by the same amount.
      auto holes = expected.front().position - tokens.front().position;
      EXPECT_EQ(bucket.startOffset ? expected.front().position - bucket.start : 0, holes);
      for (auto& token : tokens) token.position += holes;
    }
    EXPECT_EQ(expected, tokens);
    found += tokens.size();
  }
  EXPECT_EQ(full.size(), found);
  stream.start();
  EXPECT_EQ(full, drain(stream));
}

} // namespace

class PositionCheckpointsTest : public LuxirTest {};

TEST_F(PositionCheckpointsTest, valueSpans) {
  class Stack : public TokenFilter {
    bool stacked = false;
  public:
    using TokenFilter::TokenFilter;
    bool incrementToken() override {
      if (std::exchange(stacked, false)) {
        token.text = "y";
        token.positionIncrement = 0;
        return true;
      }
      if (!source().incrementToken()) return false;
      stacked = token.text == "x";
      return true;
    }
  };

  auto tokenizer = chain(chainJson("whitespace", STOP));
  tokenizer->tail = std::make_unique<Stack>(std::move(tokenizer->tail));
  std::string_view values[] = {"the red red the", "", "the the", "x"};
  TextTokenWalk::Span expected[] = {{0, 4}, {104, 104}, {204, 206}, {306, 307}};
  TextTokenWalk walk;
  std::vector<Tok> tokens;
  for (uint32_t i = 0; i < std::size(values); ++i) {
    EXPECT_EQ(expected[i], walk.value(*tokenizer, values[i], TermPolicy::REJECT, "text", [&](auto term, int32_t pos) {
      const auto& tok = tokenizer->getToken();
      tokens.push_back({i, pos, tok.startOffset, tok.endOffset, std::string(term)});
    }));
  }
  EXPECT_EQ((std::vector<Tok>{{0, 1, 4, 7, "red"}, {0, 2, 8, 11, "red"},
                            {3, 306, 0, 1, "x"}, {3, 306, 0, 1, "y"}}), tokens);
}

TEST_F(PositionCheckpointsTest, valueSpansKeepUnmarkedPositionLimits) {
  class WideWhitespace : public WhitespaceTokenizer {
    bool incrementToken() override {
      if (!WhitespaceTokenizer::incrementToken()) return false;
      token.positionIncrement = INT32_MAX;
      return true;
    }
  };
  auto head = std::make_unique<WideWhitespace>();
  auto& whitespace = *head;
  TokenChain tokenizer(whitespace, std::move(head));
  TextTokenWalk walk;
  auto visit = [](auto, int32_t pos) { EXPECT_EQ(INT32_MAX - 1, pos); };
  EXPECT_EQ((TextTokenWalk::Span{0, INT32_MAX}), walk.value(tokenizer, "x", TermPolicy::REJECT, "text", visit));
  constexpr int64_t next = (int64_t)INT32_MAX + TextPosition::GAP;
  EXPECT_EQ((TextTokenWalk::Span{next, next}), walk.value(tokenizer, "", TermPolicy::REJECT, "text", visit));
  EXPECT_THROW(walk.value(tokenizer, "y", TermPolicy::REJECT, "text", visit), DocumentError);
}

TEST_F(PositionCheckpointsTest, markedValueSpansCheckIncrementsAndGap) {
  class ElidedPositions : public WhitespaceTokenizer {
  public:
    int step = 1;
    int trailing = 0;

    bool incrementToken() override {
      if (!WhitespaceTokenizer::incrementToken()) {
        token.finalPositionIncrement = trailing;
        return false;
      }
      token.positionIncrement = step;
      return true;
    }
  };
  auto head = std::make_unique<ElidedPositions>();
  auto& positions = *head;
  TokenChain tokenizer(positions, std::move(head));
  auto value = [&](TextTokenWalk& walk, std::string_view text) {
    return walk.value<true>(tokenizer, text, TermPolicy::REJECT, "text", [](auto, auto) {});
  };
  for (auto [first, trailing] : {std::pair{0, 0}, {INT32_MAX, 0}, {1, INT32_MAX - 1}, {1, -1}}) {
    positions.step = first;
    positions.trailing = trailing;
    TextTokenWalk walk;
    EXPECT_THROW(value(walk, "x"), DocumentError);
  }
  positions.step = INT32_MAX - 1;
  positions.trailing = 0;
  TextTokenWalk walk;
  EXPECT_EQ((TextTokenWalk::Span{0, INT32_MAX - 1}), value(walk, "x"));
  EXPECT_THROW(value(walk, ""), DocumentError);
}

TEST_F(PositionCheckpointsTest, format) {
  std::string bytes;
  PositionCheckpoints::encode(std::array<uint32_t, 3>{10, 0, 3}, std::array<uint32_t, 2>{19, 34}, bytes, 2);
  EXPECT_EQ(std::string_view("\x02\x03\x64\x04\x0a\x03\x00\x26\x04\xf0", 10), bytes);
  PositionCheckpoints::encode(std::array<uint32_t, 1>{9}, std::array<uint32_t, 2>{10, 20}, bytes, 2);
  EXPECT_EQ(0, bytes[4]); // equal encoded cost, zero slope wins

  // The entry names its own gap.
  std::string_view words[] = {"a b c", "d e"};
  PositionCheckpoints::encode(std::array<uint32_t, 2>{3, 2}, {}, bytes, 2, 7);
  auto gapped = PositionCheckpoints::open(bytes, words).value();
  EXPECT_FALSE(gapped.valueAt(9));
  EXPECT_EQ(1u, gapped.valueAt(10));
  EXPECT_EQ((PositionCheckpoints::Bucket{1, 10, 12, 0, 3}), gapped.bucketAt(11));

  // One token at 512 serves grids 1 and 2, so both name it.
  std::string shared = repeat("x ", 8192);
  std::string_view sharedValues[] = {shared};
  PositionCheckpoints::encode(std::array<uint32_t, 1>{514}, std::array<uint32_t, 2>{1536, 1536}, bytes, 8);
  auto sharing = PositionCheckpoints::open(bytes, sharedValues).value();
  EXPECT_EQ((PositionCheckpoints::Bucket{0, 256, 512, 1536, 1536}), sharing.bucketAt(300));
  EXPECT_EQ((PositionCheckpoints::Bucket{0, 512, 514, 1536, 16384}), sharing.bucketAt(513));

  std::string body = repeat("word ", 2000);
  std::string_view values[] = {body};
  PositionCheckpoints::encode(std::array<uint32_t, 1>{2000}, std::array<uint32_t, 7>{
      1280, 2560, 3840, 5120, 6400, 7680, 8960}, bytes, 8);
  EXPECT_EQ(0u, (uint8_t)bytes.back()); // perfect slope, zero-width residuals
  EXPECT_EQ((PositionCheckpoints::Bucket{0, 1792, 2000, 8960, 10000}), PositionCheckpoints::open(bytes, values)->bucketAt(1999));

  // Written for a different number of values.
  EXPECT_FALSE(PositionCheckpoints::open(bytes, words));
}

TEST_F(PositionCheckpointsTest, bucketsMatchFullWalk) {
  std::string body = text(1, 8500), other = text(2, 2000), stops = repeat("the ", 900);
  std::string_view many[] = {body, "", stops, other, ""};
  for (const auto& json : {
      chainJson("unicode_word", ""),
      chainJson("unicode_word", "\"nfkc_cf\"," + std::string(STOP)),
      chainJson("unicode_word", "\"lowercase\"," + std::string(STOP)),
      chainJson("unicode_word", "\"nfkc_cf\",\"fold\",\"kstem\"," + std::string(STOP)),
      chainJson("whitespace", "\"lowercase\"," + std::string(STOP)),
      chainJson("whitespace", "\"nfkc_cf\",\"fold\",\"english_possessive\",\"kstem\"," + std::string(STOP)),
      chainJson("unicode_word", std::string(STOP) + R"(,"nfkc_cf",{"name":"stop","params":{"words":["old","running"]}})"),
      chainJson("keyword", "")}) {
    SCOPED_TRACE(json);
    auto tokenizer = chain(json);
    ASSERT_TRUE(tokenizer->tokenLocal);
    for (auto values : {std::span<const std::string_view>(many, 1), std::span<const std::string_view>(many)}) {
      auto entry = record(*tokenizer, values);
      ASSERT_FALSE(entry.empty());
      expectBuckets(*tokenizer, values, entry);
    }
  }
}

TEST_F(PositionCheckpointsTest, repeatedAnchorsAndHoles) {
  std::string body = "red " + repeat("the ", 766) + "blue " + repeat("the ", 256);
  body.resize(16384, ' ');
  std::string_view values[] = {body, "", "the the", "tail"};
  auto tokenizer = chain(chainJson("whitespace", std::string(STOP)));
  auto entry = record(*tokenizer, values);
  ASSERT_FALSE(entry.empty());
  auto checkpoints = PositionCheckpoints::open(entry, values).value();
  EXPECT_EQ(0u, checkpoints.valueAt(1023));
  for (int p : {-1, 1024, 1124, 1223, 1226, 1325, 1327}) EXPECT_FALSE(checkpoints.valueAt(p));
  EXPECT_EQ(2u, checkpoints.valueAt(1224));
  EXPECT_EQ(2u, checkpoints.valueAt(1225));
  EXPECT_EQ(3u, checkpoints.valueAt(1326));
  auto full = fullWalk(*tokenizer, values);
  ASSERT_EQ(3u, full.size());
  EXPECT_EQ(767, full[1].position);
  EXPECT_EQ(1326, full[2].position);
  expectBuckets(*tokenizer, values, entry);
}

TEST_F(PositionCheckpointsTest, analysisInputIsCutAtBothAnchors) {
  class ObservedWhitespace : public WhitespaceTokenizer {
  public:
    size_t inputSize() const { return (size_t)(end_ - base_); }
  };
  auto head = std::make_unique<ObservedWhitespace>();
  auto& observed = *head;
  TokenChain tokenizer(observed, std::move(head), false, {}, true);
  std::string body = repeat("word ", 10000);
  std::string_view values[] = {body};
  auto entry = record(tokenizer, values);
  ASSERT_FALSE(entry.empty());
  auto checkpoints = PositionCheckpoints::open(entry, values).value();
  FieldTokenStream stream(tokenizer, values);
  stream.seek(checkpoints.bucketAt(1333).value());
  auto result = drain(stream);
  ASSERT_EQ(128u, result.size());
  EXPECT_EQ(1280 * 5, result.front().start);
  EXPECT_EQ(1407 * 5, result.back().start);
  EXPECT_EQ(128u * 5, observed.inputSize());
  EXPECT_EQ((PositionCheckpoints::Bucket{0, 1280, 1408, 1280 * 5, 1408 * 5}), checkpoints.bucketAt(1333));
  EXPECT_FALSE(checkpoints.bucketAt(10000));
  for (unsigned shift : {8u, 9u}) {
    std::vector<uint32_t> anchors;
    for (unsigned pos = 1 << shift; pos < 10000; pos += 1 << shift) anchors.push_back(5 * pos);
    std::string alternate;
    PositionCheckpoints::encode(std::array<uint32_t, 1>{10000}, anchors, alternate, (uint8_t)shift);
    auto index = PositionCheckpoints::open(alternate, values).value();
    auto bucket = index.bucketAt(1333);
    ASSERT_TRUE(bucket);
    EXPECT_EQ((int32_t)(1333u >> shift << shift), bucket->start);
    EXPECT_EQ(1 << shift, bucket->end - bucket->start);
  }
}

TEST_F(PositionCheckpointsTest, eligibilityAndFallback) {
  std::string body = repeat("word ", 4000);
  std::string_view values[] = {body}, shortValue[] = {"short"};
  auto tokenizer = chain(chainJson("whitespace", ""));
  EXPECT_TRUE(record(*tokenizer, shortValue).empty());
  std::vector<std::string_view> smallAverage(161, std::string_view{});
  smallAverage.front() = body;
  EXPECT_TRUE(record(*tokenizer, smallAverage).empty());
  std::string markup = repeat("<b>word</b> ", 3000);
  std::string_view marked[] = {markup};
  EXPECT_FALSE(record(*tokenizer, marked).empty());
  for (auto json : {R"({"tokenizer":"whitespace","filters":["trim"]})",
                   R"({"tokenizer":"whitespace","char_filters":["html_strip"]})"}) {
    auto fallback = chain(json);
    EXPECT_FALSE(fallback->tokenLocal);
    EXPECT_TRUE(record(*fallback, marked).empty());
  }
  CheckpointRecorder recorder;
  ASSERT_TRUE(recorder.start(values));
  constexpr auto interval = PositionCheckpoints::INTERVAL;
  auto limit = (uint32_t)(body.size() / 64) * interval;
  EXPECT_TRUE(recorder.token(0, limit, 5));
  EXPECT_FALSE(recorder.token(0, limit + interval, 10));
  ASSERT_TRUE(recorder.start(values));
  EXPECT_FALSE(recorder.endValue(0, limit + interval + 1, body.size()));

  // A plugin's trailing hole on an empty value: no entry.
  ASSERT_TRUE(recorder.start(values));
  EXPECT_FALSE(recorder.endValue(0, 1, 0));

  class SparseWhitespace : public WhitespaceTokenizer {
    bool incrementToken() override {
      if (!WhitespaceTokenizer::incrementToken()) return false;
      token.positionIncrement = 256;
      return true;
    }
  };
  auto head = std::make_unique<SparseWhitespace>();
  auto& sparseHead = *head;
  TokenChain sparse(sparseHead, std::move(head), false, {}, true);
  ASSERT_TRUE(recorder.start(values));
  TextTokenWalk walk(&recorder);
  int32_t last = -1;
  walk.value(sparse, body, TermPolicy::TRUNCATE, "text", [&](auto, int32_t pos) { last = pos; });
  EXPECT_EQ(4000 * 256 - 1, last);
  EXPECT_FALSE(walk.recordedCheckpoints());
}

TEST_F(PositionCheckpointsTest, indexedEntriesAndMerge) {
  CollectionHelper helper;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{"id":"id",
    "body":{"type":"text","stored":true,"analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]},"variants":{
      "white":{"type":"text","analyzer":{"tokenizer":"whitespace"}},
      "plain":{"type":"text","analyzer":{"tokenizer":"whitespace","char_filters":["html_strip"]}}}},
    "tags":{"type":"text","multi":true,"stored":true,"analyzer":{"tokenizer":"keyword"}},
    "docs_only":{"type":"text","index_options":"docs","stored":true},
    "opted_out":{"type":"text","offsets":false},
    "unstored":{"type":"text","stored":false}}})", arena));
  helper.collection().setSchema(Schema::fromProto(def));
  std::string body = text(5, 5000);
  std::vector<std::string> tags(128, std::string(128, 'x'));
  ASSERT_TRUE(helper.index(flatdoc("id", "long", "body", body, "tags", tags, "unstored", body, "docs_only", body, "opted_out", body)).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "short", "body", "short"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "later", "body", body), UpdateMessage::COMMIT).success);

  std::string before[3];
  auto check = [&](size_t expectedSegments) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(expectedSegments, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    auto* info = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
    ASSERT_NE(nullptr, info);
    StoredFieldsReader stored(postings, *info);
    for (auto field : {"body__plain", "unstored", "docs_only", "opted_out"}) EXPECT_FALSE(stored.hasField(PositionCheckpoints::storedName(field)));
    auto schema = helper.collection().getSchema();
    size_t i = 0;
    for (auto field : {"body", "body__white", "tags"}) {
      EXPECT_FALSE(Schema::validFieldName(PositionCheckpoints::storedName(field)));
      SCOPED_TRACE(field);
      auto read = [&](int doc, int id) {
        std::vector<std::string> out;
        stored.readFieldById(doc, id, [&](std::span<const std::string_view> values) {
          out.assign(values.begin(), values.end());
        });
        return out;
      };
      auto id = stored.fieldId(PositionCheckpoints::storedName(field));
      ASSERT_GE(id, 0);
      EXPECT_TRUE(read(1, id).empty());
      auto entries = read(0, id);
      ASSERT_EQ(1u, entries.size());
      if (expectedSegments == 2) before[i] = entries[0];
      else EXPECT_EQ(before[i], entries[0]);
      ++i;
      auto copies = read(0, stored.fieldId(std::string_view(field) == "tags" ? "tags" : "body"));
      std::vector<std::string_view> values(copies.begin(), copies.end());
      auto tokenizer = static_cast<TextFieldType&>(*schema->getFieldTypeEx(field)).analyzer_->createChain();
      expectBuckets(*tokenizer, values, entries[0]);
    }
  };
  check(2);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  check(1);
}
