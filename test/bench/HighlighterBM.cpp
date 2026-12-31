// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/search/Collector.h"
#include "luxir/search/Highlighter.h"
#include "luxir/search/HighlightFragments.h"
#include "luxir/search/SearchOverrides.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestData.h"

using namespace luxir;
using namespace luxir::test;

static void BM_Highlighter(benchmark::State& state, int kib, int phraseLength) {
  CollectionHelper helper("highlight_bm");
  helper.clear();
  std::string body;
  std::string phrase = "red";
  for (int i = 1; i < phraseLength; ++i) phrase += " red";
  while (body.size() < (size_t)kib * 1024) {
    if (phraseLength > 2 || body.empty() || body.size() % 257 < 7) body += "red ";
    else body += "filler ";
  }
  if (phraseLength == 2) body += "red red";
  std::vector<Doc> docs;
  for (int i = 0; i < 10; ++i) docs.push_back(flatdoc("id", std::to_string(i), "body_w", body));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    auto& op = req->collection("highlight_bm").topDocs("q").fields({"id"})
        .documentFormat(api::DocFormat::ROWS).limit(10);
    if (phraseLength == 1) op.matchQuery("body_w", "red");
    else op.phraseText("body_w", phrase);
    auto* spec = api::build::allocMessage<api::Highlight>(req->mr);
    if (phraseLength > 2) {
      spec->max_fragments = 100;
      spec->fragment_size = 65536;
    }
    std::get<api::TopDocs>(op.rawOp().kind).highlight = spec;
    req->execute(false);
    ASSERT_OK(req);
    ASSERT_EQ(10, req->docList()->row_count);
    ASSERT_NE(nullptr, req->docList()->docs[0].fields.find("_highlight_"));
  };
  run();
  for (auto _ : state) run();
  state.SetBytesProcessed(state.iterations() * (int64_t)(10 * body.size()));
  state.SetItemsProcessed(state.iterations() * 10);
}

LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_1k, 1, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_10k, 10, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_100k, 100, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_1k, 1, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_10k, 10, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_100k, 100, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, dense_long_phrase, 100, 24);

// Dense terms interleaved with phrases longer than the scoring window.
static void BM_HighlighterSelect100(benchmark::State& state) {
  using namespace luxir::highlight;
  std::string text(6000, 'a');
  std::string_view values[] = {text};
  std::vector<Match> matches;
  size_t tf[2] = {};
  for (uint32_t i = 0; i < 3000; ++i) {
    uint32_t unit = i % 13 == 0;
    uint32_t last = std::min(2999u, i + 12 * unit);
    matches.push_back({0, unit, i, last, {2 * i, 2 * last + 1}});
    ++tf[unit];
  }
  RequestControl control;
  std::pmr::unsynchronized_pool_resource scratch;
  Options options{.maxFragments = 100, .size = 30};
  ASSERT_EQ(100u, select(values, matches, tf, 5, options, control, scratch).size());
  for (auto _ : state) {
    auto fragments = select(values, matches, tf, 5, options, control, scratch);
    benchmark::DoNotOptimize(fragments.data());
  }
  state.SetItemsProcessed(state.iterations() * 100);
}

LUXIR_BENCHMARK(BM_HighlighterSelect100);

// Replay decoration on five held rows. Earlier docs make the same hits either
// rare or common, without changing their text or the number of matches in it.
static void BM_HighlighterPostings(benchmark::State& state) {
  int kib = (int)state.range(0);
  bool phrase = state.range(1), common = state.range(2) == 1, dense = state.range(2) == 2, whole = state.range(3);
  unsigned shift = (unsigned)state.range(4);
  auto book = TestData::data->getBook().text();
  size_t length = (size_t)kib * 1024;
  if (skipBenchIfDataMissing(state, book.size() > length, "book.txt")) return;
  constexpr size_t page = 5, prefix = 512;
  constexpr auto name = "body_t";
  auto boundary = [](std::string_view text, size_t offset) {
    while (offset < text.size() && ((uint8_t)text[offset] & 0xc0) == 0x80) ++offset;
    return offset;
  };
  CollectionHelper helper("highlight_replay");
  helper.clear();
  std::vector<Doc> docs;
  for (size_t i = 0; i < prefix; ++i) {
    auto text = common ? "luxirquartz amber luxirquartz amber" : "ordinary words from the earlier pages";
    docs.push_back(flatdoc("id", std::to_string(i), name, text));
  }
  for (size_t i = 0; i < page; ++i) {
    size_t start = boundary(book, i * (book.size() - length) / page);
    std::string text(book.substr(start, boundary(book, start + length) - start));
    for (size_t j = i + 1; j > 0; --j) {
      size_t offset = boundary(text, j * length / (i + 2));
      text.insert(offset, " luxirquartz amber ");
    }
    docs.push_back(flatdoc("id", std::to_string(prefix + i), name, std::move(text)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto req = localReq(helper.getSearchEngine());
  req->schema = reader->schema();
  FieldResolver resolver(*req->schema);
  Query::Context context(req->requestPool, *reader);
  std::string_view terms[] = {"luxirquartz", "amber"};
  if (dense) terms[0] = "of", terms[1] = "the";
  int32_t positions[] = {0, 1};
  TermQuery termQuery(name, terms[dense]);
  PhraseQuery phraseQuery(name, terms, positions);
  Query& query = phrase ? (Query&)phraseQuery : (Query&)termQuery;
  context.createRootWeight(query, Query::NEED_SCORES);
  auto* bound = context.boundTerm(name, terms[dense]);
  ASSERT_NE(nullptr, bound);
  if (!dense) {
    ASSERT_EQ((int32_t)(common ? page + prefix : page), bound->termStats.docFreq);
  }
  auto highlighter = makeHighlighter(*req, resolver, {}, nullptr);
  HitDecorator::QuerySource source{&query, context};
  highlighter->bind({&source, 1});
  ASSERT_EQ(2u, highlighter->storedInputs().size());

  auto& postings = reader->segments().front().postingsReader();
  auto* resource = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  ASSERT_NE(nullptr, resource);
  StoredFieldsReader stored(postings, *resource);
  std::array<std::array<std::string, 2>, page> copies;
  std::array<std::array<std::string_view, 2>, page> inputs;
  std::array<segdoc, page> hits;
  std::array<uint32_t, page> rows;
  for (uint32_t i = 0; i < page; ++i) {
    int32_t doc = (int32_t)(prefix + i);
    hits[i] = segdoc(0, doc);
    rows[i] = i;
    for (size_t input = 0; input < 2; ++input) {
      ASSERT_TRUE(stored.readField(doc, highlighter->storedInputs()[input], [&](auto values) {
        ASSERT_EQ(1u, values.size());
        copies[i][input] = values.front();
      }));
      inputs[i][input] = copies[i][input];
    }
    if (shift != PositionCheckpoints::SHIFT) {
      auto chain = static_cast<TextFieldType&>(*req->schema->physical(name)).analyzer_->createChain();
      FieldTokenStream stream(*chain, std::span(inputs[i]).first(1));
      std::vector<uint32_t> anchors;
      stream.start();
      uint32_t length = 0;
      while (stream.next()) {
        length = (uint32_t)stream.position + 1;
        if (stream.position && !(stream.position & ((1 << shift) - 1)))
          anchors.push_back((uint32_t)stream.startOffset);
      }
      PositionCheckpoints::encode({&length, 1}, anchors, copies[i][1], (uint8_t)shift);
      inputs[i][1] = copies[i][1];
    }
  }
  // Use the small-page job size from stored decoration, including single-row
  // calls for long values so common postings pay for a fresh advance.
  size_t batch = std::max<size_t>(1, (64u << 10) / (length + 1));
  auto run = [&](auto&& consume) {
    std::pmr::monotonic_buffer_resource mr;
    std::array<api::Val, page> out;
    auto input = [&](size_t i, uint32_t row) { return std::span<const std::string_view>(inputs[row]).subspan(i, 1); };
    for (size_t first = 0; first < rows.size(); first += batch) {
      highlighter->decorate(hits, std::span(rows).subspan(first, std::min(batch, rows.size() - first)), input, out, mr);
    }
    consume(out);
  };
  SearchOverridesGuard guard(disableHighlightPostings, highlightPathStats);
  HighlightPathStats stats;
  highlightPathStats = &stats;
  disableHighlightPostings = false;
  run([](const auto& out) { for (const auto& row : out) EXPECT_FALSE(row.isNull()); });
  ASSERT_EQ(page, stats.count(HighlightPath::POSTINGS));
  highlightPathStats = nullptr;
  disableHighlightPostings = whole;
  for (auto _ : state) run([](const auto& out) { benchmark::DoNotOptimize(out.data()); });
  state.SetItemsProcessed(state.iterations() * page);
  state.counters["entry"] = (double)inputs[0][1].size();
}

TUNING_BENCHMARK(BM_HighlighterPostings)->MinTime(0.15)->Unit(benchmark::kMicrosecond)
    ->ArgNames({"KiB", "phrase", "common", "whole", "shift"})
    ->Apply([](benchmark::Benchmark* b) {
      for (int kib : {16, 32, 100, 1024}) {
        for (int phrase : {0, 1}) for (int common : {0, 1, 2}) for (int whole : {0, 1}) {
          b->Args({kib, phrase, common, whole, kib == 100 ? 8 : PositionCheckpoints::SHIFT});
          if (kib == 100 && !whole) {
            b->Args({kib, phrase, common, whole, 7});
            b->Args({kib, phrase, common, whole, 9});
          }
        }
      }
    });
