// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// A list whose query has steps: the test query `steps_query` builds one of its
// `steps`, and goes on to the next one while the list has fewer than `enough`
// results. Its fixed form is the last one. `pin` turns steps off and builds that one.
// The first step examines `shared` terms, and warns, for all of them.

#include <algorithm>
#include <format>
#include <latch>
#include <map>
#include <numeric>
#include <optional>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "luxir/query/QueryRegistry.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/HttpServer.h"
#include "luxir/util/Signal.h"
#include "test/CanonicalJson.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

Query* makeSteps(PluginQueryContext& ctx) {
  auto steps = ctx.params.getList("steps");
  auto pin = ctx.params.getInt("pin");
  int64_t enough = ctx.params.getInt("enough", 20), shared = ctx.params.getInt("shared", 0);
  ctx.params.rejectUnknown();
  if (pin) return ctx.parseQuery(steps.at((size_t)*pin));
  int32_t last = (int32_t)steps.size() - 1;
  return ctx.steps.build(ctx.parse, ctx.name, std::format("the last step of {}", ctx.name),
      [&](ListStep* list) -> StepSlot::Form {
        if (list && list->step == 0 && shared > 0) {
          list->record->budget.charge(shared);
          list->record->warnOnce("shared", "for all steps");
        }
        return {ctx.parseQuery(steps.at((size_t)(list ? list->step : last))), {(list ? list->step : 0) == last ? 0 : enough}};
      });
}

const bool registered = [] {
  using Kind = PluginQueryArg::Kind;
  QueryRegistry::global().add("steps_query", PluginQueryDef{makeSteps,
      {{"steps", Kind::STRING_LIST}, {"enough", Kind::NUMBER}, {"pin", Kind::NUMBER}, {"shared", Kind::NUMBER}}, "steps"});
  return true;
}();

} // namespace

class ListStepTest : public LuxirTest {
protected:
  static constexpr int docCount = 260;
  static constexpr int sizes[] = {0, 1, 4, 11, 19, 20, 21, 70, docCount};
  CollectionHelper helper{"list_step"};

  // Document i has the word wK for every K > i of sizes, so t_w:wK finds the
  // documents below K.
  static Doc doc(int i, int terms = 1) {
    std::string text;
    for (int size : sizes) {
      if (i < size) for (int n = 0; n < terms; n++) text += std::format("w{} ", size);
    }
    return flatdoc("id", std::to_string(i), "n_i", (int64_t)i, "g_s", std::format("g{}", i % 7),
                   "h_s", std::format("h{}", i / 2), "c_s", std::format("c{}", i % 3), "t_w", text);
  }

  void SetUp() override {
    ASSERT_TRUE(registered);
    helper.clear();
    std::vector<int> order(docCount);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<Doc> docs;
    for (int i : order) {
      docs.push_back(doc(i, 1 + rng.rint(4)));
      if (docs.size() == 60) helper.indexAll(docs, UpdateMessage::COMMIT), docs.clear();
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }

  static std::string stepsQuery(const std::vector<std::string>& steps, int enough = 20, int pin = -1, bool expr = false) {
    std::string list;
    const char* quote = expr ? "\\\"" : "\"";
    for (const auto& step : steps) list += std::format("{}{}{}{}", list.empty() ? "" : ",", quote, step, quote);
    if (expr) return std::format("\"steps_query([{}],enough={}{})\"", list, enough, pin < 0 ? "" : std::format(",pin={}", pin));
    return std::format(R"({{"plugin":{{"name":"steps_query","params":{{"steps":[{}],"enough":{}{}}}}}}})",
        list, enough, pin < 0 ? "" : std::format(",\"pin\":{}", pin));
  }

  // Queries around `@` that match no document without it.
  static std::string randomArms() {
    static constexpr std::string_view arms[] = {
        R"({"boost":{"boost":2,"query":@}})", R"({"constant_score":{"query":@}})",
        R"j({"rescore":{"expr":"mul(score,n_i)","query":@}})j",
        R"j({"rescore":{"expr":"n_i","min_score":5,"query":@}})j",
        R"({"boolean":{"required":[@],"optional":["c_s:c1"]}})", R"({"boolean":{"required":["n_i:<150",@]}})",
        R"j({"boolean":{"required":[@,{"boost":{"boost":3,"query":"c_s:c1 OR c_s:c0"}}],"optional":["steps_query(['g_s:g1','g_s:g2'])"]}})j",
        R"({"boolean":{"required":[@],"optional":["g_s:g1","n_i:<5"],"filter":["n_i:<30"],"prohibited":["n_i:4"]}})"};
    std::string around = "@";
    for (int n = rng.rint(3); n > 0; n--) around = within(around, arms[rng.rint(std::size(arms))]);
    return around;
  }
  static std::string within(std::string around, std::string_view query) {
    return around.replace(around.find('@'), 1, query);
  }

  struct Shape {
    std::string list;
    std::string withoutSelections;
  };

  // The options of a list, and the options for counting without selections.
  static Shape randomShape() {
    auto pick = [](std::initializer_list<const char*> choices) { return choices.begin()[rng.rint(choices.size())]; };
    const char* selected = R"("c":{"field_facet":{"field":"c_s","selected":["c1"]}},"g":{"field_facet":{"field":"g_s","selected":["g1","g2"]}})";
    const char* routed = R"("filter":[{"query":"n_i:<30","except_ops":["c"]}],)";
    const char* routedAndOrdinary = R"("filter":["-n_i:3",{"query":"c_s:c0","except_ops":["c"]}],)";
    std::string ops = pick({"", "", R"j("c":{"field_facet":{"field":"c_s"}},"sum":"sum(n_i)")j",
        R"("c":{"field_facet":{"field":"c_s","ops":{"g":{"field_facet":{"field":"g_s"}},"in":{"top_docs":{"limit":2,"fields":["id"]}}}}})",
        selected,
        R"("in":{"top_docs":{"query":"n_i:<200","limit":3,"fields":["id"]}})"});
    auto shape = std::format(R"("fields":["id"],"limit":{},"offset":{},{}{}{})",
        pick({"0", "1", "10", "40"}), pick({"0", "0", "3"}),
        pick({"", "", R"("count_limit":-1,)", R"("count_limit":1,)", R"("count_limit":-2,)"}),
        pick({"", "", R"("sort":"n_i desc",)", R"("sort":["c_s asc","score desc"],)"}),
        pick({"", "", R"("collapse":"g_s",)", R"("collapse":"h_s",)", R"("diversify":{"field":"c_s","max_per_key":2},)",
              R"j("collapse":{"field":"h_s","sort":["n desc"],"ops":{"n":"max(n_i)"}},)j"}));
    std::string_view filter = ops.starts_with("\"c\"") ? pick({"", routedAndOrdinary, routed})
        : pick({"", "", R"("filter":["n_i:<17"],)"});
    auto list = std::format(R"({}{}"ops":{{{}}})", shape, filter, ops);
    if (filter == routedAndOrdinary) return {std::move(list), shape + R"("filter":["-n_i:3"])"};
    if (filter == routed || ops == selected) return {std::move(list), shape + R"("ops":{})"};
    return {std::move(list), {}};
  }

  static LocalReqHandle runOn(CollectionHelper& helper, std::string_view collection, const std::string& ops, int32_t maxParallel = -2) {
    auto req = localReq(helper.getSearchEngine());
    std::string json = std::format(R"({{"profile":true,"ops":{{{}}}}})", ops);
    EXPECT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, json), req->mr)) << json;
    req->collection(collection).execute(maxParallel);
    return req;
  }
  LocalReqHandle run(const std::string& ops, int32_t maxParallel = -2) {
    auto req = runOn(helper, "list_step", ops, maxParallel);
    EXPECT_OK(req) << ops;
    return req;
  }

  // The first step with enough results for the list, or the last.
  int settledStep(const std::vector<std::string>& steps, const std::string& around, const Shape& shape, int enough) {
    int last = (int)steps.size() - 1;
    for (int at = 0; at < last; ++at) {
      auto query = within(around, stepsQuery(steps, enough, at));
      int64_t selected = count(query, shape.list);
      if (selected >= enough || (selected > 0 && !shape.withoutSelections.empty()
          && count(query, shape.withoutSelections) >= enough)) return at;
    }
    return last;
  }

  // The shape with another page.
  static std::string paged(std::string shape, int limit, int offset = 0) {
    size_t from = shape.find("\"limit\""), to = shape.find(',', shape.find("\"offset\""));
    return shape.replace(from, to - from, std::format(R"("limit":{},"offset":{})", limit, offset));
  }
  // The documents or groups that a list has for `query`.
  int64_t count(const std::string& query, const std::string& shape) {
    return (int64_t)run(topDocs("q", query, paged(shape, -1)))->getAllDocs("q").size();
  }

  // What the lists are given, of all documents.
  std::string domain;
  void randomDomain() {
    static constexpr std::string_view domains[] = {"", "", R"("domain":{"filter":["n_i:<60"]},)", R"("domain":{"filter":["-n_i:<10","n_i:<25"]},)"};
    domain = domains[rng.rint(std::size(domains))];
  }

  std::string topDocs(std::string_view name, const std::string& query, const std::string& shape) const {
    return std::format(R"("{}":{{{}"top_docs":{{"query":{},{}}}}})", name, domain, query, shape);
  }

  // The results without the profile, and without bounded counts: how far one
  // goes depends on the collection.
  static std::string results(const LocalReq& req) {
    EXPECT_EQ(1u, req.responses.size());
    auto proto = req.responses[0]->proto;
    proto.profile.reset();
    for (const auto& [name, op] : req.proto.ops) {
      const auto* top = std::get_if<api::TopDocs>(&op->kind);
      if (!top || top->count_limit.value_or(0) == 0 || top->count_limit == -1) continue;
      auto& list = const_cast<api::DocList&>(*(**proto.ops.find(name)).docList());
      list.found.reset();
      list.found_gte = list.found_estimated = false;
    }
    std::string json;
    EXPECT_TRUE(api::write_json(proto, json));
    return canonicalJsonText(json);
  }

  static std::vector<std::string> ids(const LocalReq& req, std::string_view name = "q") {
    std::vector<std::string> out;
    for (const auto& doc : req.getAllDocs(name)) out.push_back(std::get<std::string>(doc.front().val));
    return out;
  }

  // The steps of the list `q`, as the request keeps them.
  static const ListStep& stepOf(const LocalReq& req) {
    auto& root = static_cast<RootOp::Calc*>(req.rootCalc.get())->getOp();
    return *static_cast<TopDocsReq&>(*root.subOps.at("q")).step;
  }

  // What explain says of the queries with steps.
  std::vector<std::string> notes(const std::string& ops) {
    auto req = localReq(helper.getSearchEngine());
    std::string json = std::format(R"({{"collection":"list_step","ops":{{{}}}}})", ops);
    EXPECT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, json), req->mr)) << json;
    std::vector<std::string> out;
    for (auto& note : helper.getSearchEngine().explain(req->rawRequest(), {})) {
      if (note.contains(": step ") || note.contains("steps_query")) out.push_back(std::move(note));
    }
    return out;
  }

  // What the profile says of each run of a list.
  static std::vector<std::string> runs(const LocalReq& req, std::string_view name = "q") {
    std::vector<std::string> out;
    for (const auto& op : req.responses.back()->proto.profile->ops) {
      for (const auto& piece : op.pieces) {
        if (op.name == name && piece.kind == "step") out.emplace_back(piece.details.front());
      }
    }
    return out;
  }
};

TEST_F(ListStepTest, tellsExactlyWhetherResultsAreTooFewForAnyPage) {
  for (int i : {2, 15, 18, 100}) helper.deleteById(std::to_string(i), UpdateMessage::COMMIT);
  for (int i = 0; i < 80 * effort; i++) {
    randomDomain();
    auto shape = randomShape();
    std::string around = randomArms();
    std::string query = std::format("t_w:w{}", sizes[1 + rng.rint(std::size(sizes) - 1)]);
    auto fixed = within(around, std::format("\"{}\"", query));
    bool selections = !shape.withoutSelections.empty();
    int64_t selected = count(fixed, shape.list);
    int64_t found = selections ? count(fixed, shape.withoutSelections) : selected;
    for (int64_t enough : {found, found + 1}) {
      if (enough == 0) continue;
      auto steps = within(around, stepsQuery({query, "n_i:<0"}, (int)enough, -1, rng.rint(2)));
      std::vector<std::string> expected{"step 0"};
      if (selections && selected == 0) {
        expected = {"step 0: none with selections", "step 1"};
      } else if (enough > found) {
        expected = {selections ? "step 0: too few without selections"
            : std::format("step 0: fewer than {} {}", enough, shape.list.contains("\"collapse\"") ? "groups" : "documents"),
            "step 1"};
      }
      for (int limit : {0, 1, 40}) {
        auto page = paged(shape.list, limit, 3 * rng.rint(2));
        EXPECT_EQ(expected, runs(*run(topDocs("q", steps, page), rng.rint(2) ? -1 : -2))) << steps << " " << page;
      }
    }
  }
}

TEST_F(ListStepTest, roundsAnswerAsTheStepThatTheCountsSelect) {
  for (int i : {2, 15, 18, 100}) helper.deleteById(std::to_string(i), UpdateMessage::COMMIT);
  for (int i = 0; i < 100 * effort; i++) {
    randomDomain();
    int lists = 1 + rng.rint(3);
    std::string rounds, pinned;
    for (int l = 0; l < lists; l++) {
      auto shape = randomShape();
      std::string name = std::format("q{}", l), around = randomArms();
      std::vector<std::string> steps;
      for (int n = 1 + rng.rint(3); n > 0; n--) {
        steps.push_back(std::format("t_w:w{}", sizes[rng.rint(std::size(sizes))]));
        if (rng.rint(3) == 0) steps.back() += " OR n_i:7";
      }
      int enough = 1 + rng.rint(30);
      bool beside = rng.rint(4) == 0, off = rng.rint(2), first = rng.rint(2);
      auto with = [&](int pin) {
        if (!beside) return around;
        auto other = stepsQuery({"n_i:<20", "n_i:<170"}, enough, pin);
        return within(around, std::format(R"({{"name":"both{}","boolean":{{"required":[{}]}}}})", l,
                                          first ? "@," + other : other + ",@"));
      };
      bool fixed = beside && !off;
      int settled = fixed ? (int)steps.size() - 1 : settledStep(steps, with(0), shape, enough);
      rounds += topDocs(name, within(with(off ? 0 : -1), stepsQuery(steps, enough, -1, rng.rint(2))), shape.list) + ",";
      pinned += topDocs(name, within(with(off ? 0 : 1), stepsQuery(steps, enough, settled)), shape.list) + ",";
    }
    std::string facet = R"("all":{"field_facet":{"field":"c_s"}})";
    auto expected = results(*run(pinned + facet)), actual = results(*run(rounds + facet, rng.rint(2) ? -1 : -2));
    ASSERT_EQ(expected, actual) << rounds;
  }
}

// The unselected domain meets the threshold and the selected list has results.
TEST_F(ListStepTest, facetsCountWithTheStepOfTheirList) {
  auto query = stepsQuery({"t_w:w21", "t_w:w70"});
  for (auto [filter, selected] : {std::pair(R"("filter":[{"query":"c_s:c0","except_ops":["c"]}],)", ""),
                                  std::pair("", R"("selected":["c0"],)")}) {
    for (int limit : {0, 3}) {
      auto ops = topDocs("q", query, std::format(R"("limit":{},"fields":["id"],"count_limit":-1,{}"ops":{{"c":{{"field_facet":{{
          "field":"c_s",{}"ops":{{"g":{{"field_facet":{{"field":"g_s","limit":-1}}}}}}}}}}}})", limit, filter, selected));
      auto req = run(ops);
      EXPECT_EQ((std::vector<std::string>{"step 0"}), runs(*req)) << ops;
      EXPECT_EQ((std::vector<std::string>{
          "op q: step 0 of the query; the next one runs for fewer than 20 documents without selections, or none with them"
      }), notes(ops));
      EXPECT_EQ(7, req->getMatchCount()) << ops;
      const auto& facet = *req->docList("q")->ops.at("c")->facetResult();
      EXPECT_EQ((std::vector<int64_t>{7, 7, 7}), std::vector(facet.counts.begin(), facet.counts.end())) << ops;
      const auto& nested = std::get<api::ArrVal>(facet.ops.at("g")->kind).v;
      ASSERT_EQ(facet.counts.size(), nested.size());
      for (size_t i = 0; i < nested.size(); i++) {
        const auto& counts = nested[i].facetResult()->counts;
        EXPECT_EQ(facet.counts[i], std::accumulate(counts.begin(), counts.end(), (int64_t)0)) << ops;
      }
    }
  }
}

TEST_F(ListStepTest, laterStepsKnowTheDocumentsOfTheFirst) {
  // Equal scores are in the order of the index.
  auto all = ids(*run(topDocs("q", R"({"all":true})", R"("limit":-1,"fields":["id"])")));
  std::map<std::string, segdoc> rows;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (auto& segment : reader->segments()) {
    for (int doc = 0; doc < segment.maxDoc(); doc++) rows[all.at(rows.size())] = segdoc(segment.ord, doc);
  }
  for (int i = 0; i < 100 * effort; i++) {
    std::string shape = randomShape().list, around = randomArms();
    std::string query = std::format("\"t_w:w{}\"", sizes[rng.rint(7)]);
    std::vector<std::string> steps{query.substr(1, query.size() - 2), "n_i:<5", "n_i:<150"};
    auto req = run(topDocs("q", within(around, stepsQuery(steps, 1 + rng.rint(30))), shape), rng.rint(2) ? -1 : -2);
    const ListStep& list = stepOf(*req);
    bool known = !shape.contains("collapse") && !shape.contains("diversify") && !shape.contains("\"limit\":0,");
    ASSERT_EQ(list.step > 0 && known, list.first.has_value()) << around << " " << shape;
    if (!list.first) continue;
    std::vector<segdoc> expected;
    for (const auto& id : ids(*run(topDocs("q", within(around, query), paged(shape, -1))))) expected.push_back(rows.at(id));
    std::ranges::sort(expected);
    EXPECT_TRUE(std::ranges::equal(expected, *list.first)) << around << " " << shape;
  }
  // No documents is something that a list can know as well.
  auto req = run(topDocs("q", stepsQuery({"n_i:<0", "n_i:<5"}), R"("fields":["id"])"));
  ASSERT_TRUE(stepOf(*req).first);
  EXPECT_TRUE(stepOf(*req).first->empty());
}

TEST_F(ListStepTest, nineteenDocumentsAreTooFewForTwenty) {
  std::string shape = R"("fields":["id"])";
  std::vector<std::string> both{"step 0: fewer than 20 documents", "step 1"}, first{"step 0"};
  auto list = [&](const char* more) { return run(topDocs("q", stepsQuery({"t_w:w20", "t_w:w70"}), shape + more)); };
  EXPECT_EQ(first, runs(*list("")));
  EXPECT_EQ(both, runs(*list(R"(,"filter":["-n_i:5"])")));
  helper.deleteById("5", UpdateMessage::COMMIT);
  EXPECT_EQ(both, runs(*list("")));
  EXPECT_EQ(first, runs(*run(topDocs("q", stepsQuery({"t_w:w21", "t_w:w70"}), shape))));
}

TEST_F(ListStepTest, onlyTheListsWithTooFewDocumentsRunAgain) {
  std::string shape = R"("limit":3,"fields":["id"],"count_limit":-1)";
  auto req = run(topDocs("few", stepsQuery({"t_w:w4", "t_w:w11", "t_w:w70"}), shape) + ","
      + topDocs("many", stepsQuery({"t_w:w21", "t_w:w70"}), shape) + "," + topDocs("plain", "\"t_w:w4\"", shape)
      + R"(,"all":{"field_facet":{"field":"c_s"}})");
  EXPECT_EQ((std::vector<std::string>{"step 0: fewer than 20 documents", "step 1: fewer than 20 documents", "step 2"}),
            runs(*req, "few"));
  EXPECT_EQ(std::vector<std::string>{"step 0"}, runs(*req, "many"));
  EXPECT_EQ(70, req->getMatchCount("few"));
  EXPECT_EQ(21, req->getMatchCount("many"));
  EXPECT_EQ(4, req->getMatchCount("plain"));
  EXPECT_EQ(1u, req->responses.size());
  auto& response = req->responses[0]->proto;
  EXPECT_EQ(4u, response.ops.size());
  size_t segments = 0;
  for (const auto& op : response.profile->ops) if (op.name == "all") segments += op.pieces.size();
  EXPECT_EQ(helper.getIndexWriter()->snapshots.readers.getReader()->segments().size(), segments);
}

// A list that runs again reports as if it had only run with its last step, and
// one that does not keeps what it reported in the first round.
TEST_F(ListStepTest, aListReportsItsLastRound) {
  auto reports = [&](int pin) {
    std::string shape = R"j("fields":["id"],"ops":{"c":{"field_facet":{"field":"c_s"}},"r":"sqrt(max(n_i)-9)"})j";
    auto req = run(topDocs("q", stepsQuery({"simple_query('no_such_field:*', fields=[t_w], qualifiers=['*'])", "n_i:>500", "t_w:w4", "t_w:w70"}, 20, pin), shape)
        + "," + topDocs("s", R"("simple_query('no_such_field:*', fields=[t_w], qualifiers=['*']) OR t_w:w4")", shape) + "," + topDocs("none", "\"n_i:>500\"", shape));
    std::vector<std::string> out;
    for (const auto& warning : req->respWarnings()) out.push_back(std::format("{}: {}", warning.code, warning.message));
    for (const auto& op : req->responses[0]->proto.profile->ops) {
      for (const auto& piece : op.pieces) {
        if (piece.kind != "step") out.push_back(std::format("{} {} {}", op.name, piece.segment, piece.strategy));
      }
    }
    return out;
  };
  auto expected = reports(3);
  for (const char* part : {"exists_field_unknown", "aggregate_eval_failed", "c 0", "pruning 0"}) {
    EXPECT_TRUE(std::ranges::any_of(expected, [&](const auto& line) { return line.starts_with(part); })) << part;
  }
  EXPECT_EQ(expected, reports(-1));
}

// `s` streams before `q` runs again: its header has nothing of the other list.
TEST_F(ListStepTest, aDocumentStreamHasTheWarningsOfEachList) {
  HttpServer server(helper.getNode(), 1, 0);
  server.start();
  auto search = [&](int pin) {
    auto steps = stepsQuery({"simple_query('first_field:*', fields=[t_w], qualifiers=['*'])", "t_w:w70 OR simple_query('last_field:*', fields=[t_w], qualifiers=['*'])"}, 20, pin);
    auto response = httpRequest(server.getPort(), http::verb::post, "/collections/list_step/_search?format=docs",
        std::format(R"({{"max_parallel":-2,"ops":{{{},{}}}}})", topDocs("q", steps, R"("limit":-1,"batch_size":9,"fields":["id"])"),
            topDocs("s", "\"t_w:w11\"", R"("batch_size":2,"fields":["id"],"sort":"n_i asc")")));
    EXPECT_EQ(200, response.result_int()) << response.body();
    std::vector<std::string> lines;
    std::istringstream body(response.body());
    for (std::string line; std::getline(body, line);) lines.push_back(line);
    std::ranges::sort(lines);  // The lists take turns in another order.
    lines.erase(std::ranges::unique(lines).begin(), lines.end());
    return lines;
  };
  auto expected = search(1);
  EXPECT_TRUE(std::ranges::any_of(expected, [](const auto& line) { return line.contains(R"("op":"q","warnings")") && line.contains("last_field"); }));
  EXPECT_EQ(expected, search(-1));
  server.shutdown();
}

// A request within the limits with its last steps is so with the ones before,
// but for the work that these share.
TEST_F(ListStepTest, theBudgetIsForTheLastRoundOfEachList) {
  static constexpr int shared = 100;
  auto search = [&](int64_t limit, int pin) {
    LuxirConfig config;
    config.search.multiterm_max_terms_examined = limit;
    LuxirNode node(config);
    CollectionHelper limited(node);
    std::vector<Doc> docs;
    for (int i = 0; i < docCount; i++) docs.push_back(doc(i));
    limited.indexAll(docs, UpdateMessage::COMMIT);
    auto wildcard = [](std::string_view part) { return within(R"({"wildcard":{"field":"h_s","pattern":"*@*"}})", part); };
    // This filter has no key, so every round plans it anew.
    auto domainFilter = [&](std::string_view part) { return within(R"j({"rescore":{"expr":"n_i","min_score":5,"query":@}})j", wildcard(part)); };
    auto list = [&](const char* name, const char* domain, const std::string& query) {
      return std::format(R"("{}":{{"domain":{{"filter":[{}]}},"top_docs":{{"query":{{"boolean":{{"required":[{}],"optional":[{}]}}}}}}}})",
          name, domainFilter(domain), query, wildcard("h"));
    };
    auto steps = stepsQuery({"t_w:w4", "t_w:w11", "t_w:w70"}, 20, pin);
    steps.insert(steps.find("\"enough\""), std::format("\"shared\":{},", shared));
    auto req = runOn(limited, "main", list("q", "1", steps) + "," + list("s", "2", "\"t_w:w4\""));
    if (!req->ok()) return std::string(req->errorCode());
    EXPECT_EQ(pin < 0 ? 3u : 0u, runs(*req).size());
    EXPECT_EQ(pin < 0 ? 1u : 0u, req->respWarnings().size());
    return std::format("{} examined", req->multiTermBudget.termsExamined());
  };
  EXPECT_EQ("520 examined", search(1'000'000, 2));
  EXPECT_EQ("620 examined", search(520 + shared, -1));
  EXPECT_EQ("too_many_terms_examined", search(520 + shared - 1, -1));
}

TEST_F(ListStepTest, aQueryHasAtMostSixteenSteps) {
  std::string shape = R"("fields":["id"])";
  std::vector<std::string> steps(16, "t_w:w4");
  EXPECT_EQ(16u, runs(*run(topDocs("q", stepsQuery(steps), shape))).size());
  steps.push_back("t_w:w70");
  auto req = runOn(helper, "list_step", topDocs("q", stepsQuery(steps), shape));
  EXPECT_EQ("internal", req->errorCode());
  EXPECT_EQ("query type 'steps_query' has more than 16 steps", req->errorMsg());
  EXPECT_EQ(1u, runs(*run(topDocs("q", stepsQuery(steps, 4), shape))).size());
}

TEST_F(ListStepTest, onlyOneRequiredQueryOfARootListHasSteps) {
  auto steps = stepsQuery({"t_w:w4", "t_w:w11"});
  std::string shape = R"("fields":["id"],"count_limit":-1)";
  using Notes = std::vector<std::string>;
  EXPECT_EQ(Notes{"op q: step 0 of the query; the next one runs for fewer than 20 documents"}, notes(topDocs("q", steps, shape)));

  std::string path = "op q: only the last step of steps_query: steps need a path of required clauses, without min_match";
  for (auto [around, found] : std::initializer_list<std::pair<const char*, int>>{
           {R"({"boolean":{"required":[@],"optional":["n_i:<3"],"min_match":1}})", 3},
           {R"({"boolean":{"optional":[@]}})", 11}, {R"({"boolean":{"filter":[@]}})", 11},
           {R"({"boolean":{"required":["n_i:<200"],"prohibited":[@]}})", 189},
           {R"({"dis_max":{"queries":[@]}})", 11}, {R"({"boost":{"query":{"boolean":{"filter":[@]}}}})", 11}}) {
    auto ops = topDocs("q", within(around, steps), shape);
    auto req = run(ops);
    EXPECT_EQ(found, req->getMatchCount()) << ops;
    EXPECT_TRUE(runs(*req).empty()) << ops;
    EXPECT_EQ(Notes{path}, notes(ops)) << ops;
  }

  // Both have their last step, whichever comes first, and nothing tells of another.
  auto other = stepsQuery({"t_w:w1", "t_w:w70"}, 20, -1, true);
  std::vector<std::string> warns{
      "steps_query(['t_w:w1','t_w:w4']) OR simple_query('no_such_field:*', fields=[t_w], qualifiers=['*'])", "t_w:w11"};
  EXPECT_EQ(1u, run(topDocs("q", stepsQuery(warns, 20, 0), shape))->respWarnings().size());
  auto noisy = stepsQuery(warns);
  for (auto [first, second] : {std::pair(noisy, other), std::pair(other, noisy)}) {
    for (const char* around : {R"({"name":"both","boolean":{"required":[@,@]}})",
                               R"({"boolean":{"required":[{"boolean":{"required":["n_i:<200",@]}},{"boost":{"query":@}}]}})"}) {
      auto ops = topDocs("q", within(within(around, first), second), shape);
      auto req = run(ops);
      EXPECT_EQ(11, req->getMatchCount()) << ops;
      EXPECT_TRUE(runs(*req).empty()) << ops;
      EXPECT_TRUE(req->respWarnings().empty()) << ops;
      EXPECT_EQ(Notes{"op q: only the last step of steps_query: the list requires more than one query with steps"}, notes(ops)) << ops;
    }
  }
  Notes further{"op q: step 0 of the query; the next one runs for fewer than 20 documents"};
  auto off = stepsQuery({"t_w:w19", "t_w:w4"}, 20, 0);
  for (auto [first, second] : {std::pair(steps, off), std::pair(off, steps)}) {
    auto ops = topDocs("q", within(within(R"({"boolean":{"required":[@,@]}})", first), second), shape);
    auto req = run(ops);
    EXPECT_EQ(11, req->getMatchCount()) << ops;
    EXPECT_EQ((Notes{"step 0: fewer than 20 documents", "step 1"}), runs(*req)) << ops;
    EXPECT_EQ(further, notes(ops)) << ops;
  }
  auto beside = topDocs("q", within(within(R"({"boolean":{"required":["n_i:<200",@],"optional":[@]}})", steps), other), shape);
  EXPECT_EQ((Notes{"step 0: fewer than 20 documents", "step 1"}), runs(*run(beside)));
  EXPECT_EQ((Notes{path, further.front()}), notes(beside));

  auto ops = std::format(R"("q":{{"top_docs":{{"ops":{{{}}}}}}})", topDocs("in", steps, shape));
  auto below = run(ops);
  EXPECT_EQ(11, *(**below->docList("q")->ops.find("in")).docList()->found);
  EXPECT_EQ(Notes{"op in: only the last step of steps_query: the list is not at the root of the request"}, notes(ops));

  ops = std::format(R"("q":{{"fusion":{{"rrf":{{}},"sources":{{"s":{{"query":{}}}}}}}}})", steps);
  EXPECT_EQ(10u, run(ops)->getDocs("q").size());
  EXPECT_EQ(Notes{"op s: only the last step of steps_query: the list is a source of a fusion"}, notes(ops));
}

TEST_F(ListStepTest, listsBelowAListThatMayRunAgainDoNotStream) {
  std::string in = R"("fields":["id"],"ops":{"in":{"top_docs":{"batch_size":2,"fields":["id"]}}})";
  EXPECT_LT(1u, run(topDocs("q", "\"t_w:w4\"", in))->responses.size());
  auto req = run(topDocs("q", stepsQuery({"t_w:w4", "t_w:w21", "t_w:w70"}), in));
  EXPECT_EQ(1u, req->responses.size());
  EXPECT_EQ(10, (**req->docList("q")->ops.find("in")).docList()->row_count);
}

// The first round ends on the connection's thread while `s` waits for the
// connection, so the next one starts at the end of that stream.
TEST_F(ListStepTest, aRoundFollowsAStreamThatWaitedForItsConnection) {
  HttpServer server(helper.getNode(), 1, 0, /*streamBufferBytes=*/1);
  server.start();
  std::atomic<int> queued{0};
  Signal::listen("searchEnqueue", [&](void*, void*, void*) -> void* { queued++; return nullptr; });
  auto search = [&](int parallel, int pin) {
    auto response = httpRequest(server.getPort(), http::verb::post, "/collections/list_step/_search",
        std::format(R"({{"max_parallel":{},"ops":{{{},{}}}}})", parallel,
            topDocs("q", stepsQuery({"t_w:w4", "t_w:w70"}, 20, pin), R"("limit":3,"fields":["id"],"count_limit":-1)"),
            topDocs("s", "\"t_w:w11\"", R"("batch_size":2,"fields":["id"],"sort":"n_i asc")")));
    EXPECT_EQ(200, response.result_int()) << response.body();
    std::vector<std::string> lines;
    std::istringstream body(std::regex_replace(response.body(), std::regex(R"("took_us":\d+)"), R"("took_us":0)"));
    for (std::string line; std::getline(body, line);) lines.push_back(canonicalJsonText(line));
    return lines;
  };
  for (int parallel : {-2, -1, 0, 1}) {
    auto expected = search(parallel, 1);
    EXPECT_LT(2u, expected.size());
    auto pauses = streamPauseCount.load();
    int before = queued;
    EXPECT_EQ(expected, search(parallel, -1));
    EXPECT_LT(pauses, streamPauseCount.load());
    // The whole search leaves the connection's thread with 1, and with 0 if it was not cheap before.
    if (parallel < 0) {
      EXPECT_EQ(before + 1, queued);
    }
  }
  Signal::unlisten("searchEnqueue");
  server.shutdown();
}

namespace {

// Parks its first streamed batch, and tells when the final response came.
class ParkedReq : public LocalReq {
public:
  std::stop_source stop;
  std::function<void()> resume;
  std::latch final{1};
  ReplyStatus answer = ReplyStatus::PAUSE;
  using LocalReq::LocalReq;

  ReplyStatus reply(SearchResponse& response) override {
    bool last = response.last;
    LocalReq::reply(response);
    if (last) final.count_down();
    return last ? ReplyStatus::OK : std::exchange(answer, ReplyStatus::OK);
  }
  void resumeWhenDrained(std::function<void()> callback) override { resume = std::move(callback); }
};

} // namespace

class ListStepStreamTest : public ListStepTest {
protected:
  std::optional<LocalReqHandle> handle;
  ParkedReq* req = nullptr;

  // Two rounds of `q` around a stream of `s`, which the first round leaves parked.
  void start(const std::string& second = "t_w:w70") {
    auto* arena = createArena();
    req = arenaCreate<ParkedReq>(*arena, helper.getSearchEngine(), *arena);
    handle.emplace(req);
    req->control.setStopToken(req->stop.get_token());
    std::string json = std::format(R"({{"collection":"list_step","profile":true,"ops":{{{},{}}}}})",
        topDocs("q", stepsQuery({"t_w:w4", second}),
            R"("limit":3,"batch_size":2,"fields":["id"],"count_limit":-1,"filter":["n_i:<200"])"),
        topDocs("s", "\"t_w:w11\"", R"("limit":5,"batch_size":2,"fields":["id"],"sort":"n_i asc")"));
    ASSERT_TRUE(api::read_json(req->rawRequest(), build::arenaStr(req->mr, json), req->mr));
  }
  void startParked(const std::string& second = "t_w:w70") {
    start(second);
    req->execute(-2);
    ASSERT_TRUE(req->resume);
    ASSERT_FALSE(req->final.try_wait());
  }
  void expectError(std::string_view code) {
    waitForLatch(req->final);
    const auto& final = req->responses.back()->proto;
    ASSERT_TRUE(final.error);
    EXPECT_EQ(code, final.error->code) << final.error->message;
    EXPECT_TRUE(final.ops.empty());
    EXPECT_EQ(1, std::ranges::count(req->responses, true, &SearchResponse::last));
  }
  std::vector<std::string> ids(std::string_view name) { return ListStepTest::ids(*req, name); }
};

TEST_F(ListStepStreamTest, theNextRoundWaitsForAParkedStream) {
  startParked();
  EXPECT_TRUE(std::ranges::none_of(req->responses, [](auto* r) { return r->proto.ops.contains("q"); }));
  req->resume();
  waitForLatch(req->final);
  ASSERT_FALSE(req->responses.back()->proto.error);
  EXPECT_EQ((std::vector<std::string>{"0", "1", "2", "3", "4"}), ids("s"));
  EXPECT_EQ(3u, ids("q").size());
  for (const auto* response : req->responses) {
    for (const auto& [name, val] : response->proto.ops) EXPECT_TRUE(val->docList()) << name;
  }
  const auto* list = (**req->responses.back()->proto.ops.find("q")).docList();
  EXPECT_EQ(70, list->found);
}

TEST_F(ListStepStreamTest, anErrorOfALaterRoundFailsTheRequest) {
  startParked("no_such_function(");
  req->resume();
  expectError("invalid_request");
}

TEST_F(ListStepStreamTest, aRoundThatCannotStartFailsTheRequest) {
  startParked();
  Signal::listen("searchEnqueue", [](void*, void*, void*) -> void* { throw std::bad_alloc(); });
  req->resume();
  Signal::unlisten("searchEnqueue");
  expectError("resource_exhausted");
}

TEST_F(ListStepStreamTest, aStopBetweenRoundsFailsTheRequest) {
  startParked();
  Signal::listen("searchEnqueue", [this](void*, void*, void*) -> void* { req->stop.request_stop(); return nullptr; });
  req->resume();
  waitForLatch(req->final);
  Signal::unlisten("searchEnqueue");
  expectError("request_cancelled");
}

TEST_F(ListStepStreamTest, aDeadlineBetweenRoundsFailsTheRequest) {
  startParked();
  Signal::listen("searchEnqueue", [this](void*, void*, void*) -> void* {
    req->control.bindCancellation(req->stop.get_token(), RequestControl::Clock::now());
    return nullptr;
  });
  req->resume();
  waitForLatch(req->final);
  Signal::unlisten("searchEnqueue");
  expectError("deadline_exceeded");
  EXPECT_EQ(std::vector<std::string>{"step 0: fewer than 20 documents"}, runs(*req));
}

TEST_F(ListStepStreamTest, aStopWithinARoundFailsTheRequest) {
  startParked();
  Signal::listen("searchRootChildStart", [this](void*, void*, void*) -> void* { req->stop.request_stop(); return nullptr; });
  req->resume();
  waitForLatch(req->final);
  Signal::unlisten("searchRootChildStart");
  expectError("request_cancelled");
}

TEST_F(ListStepStreamTest, aStreamWithoutAClientEndsTheRequest) {
  start();
  req->answer = SearchRequest::ReplyStatus::CANCEL;
  req->execute(-2);
  expectError("request_cancelled");
  EXPECT_EQ(std::vector<std::string>{"step 0: fewer than 20 documents"}, runs(*req));
}

// The request waits, runs and counts as one search, whatever its rounds.
TEST_F(ListStepStreamTest, roundsAreOneSearch) {
  auto count = [&](MetricStage stage) {
    auto outcomes = helper.getNode().metrics->counts().activities[metricActivity(stage)].completed;
    return std::accumulate(std::begin(outcomes), std::end(outcomes), (uint64_t)0);
  };
  auto searches = count(MetricStage::SEARCH), waits = count(MetricStage::SEARCH_QUEUE_WAIT);
  auto bodies = count(MetricStage::SEARCH_EXECUTION);
  start();
  helper.getSearchEngine().dispatch(*req, -2, SearchEngine::Receiver::MAY_EXECUTE);
  req->resume();
  waitForLatch(req->final);
  EXPECT_EQ(searches + 1, count(MetricStage::SEARCH));
  EXPECT_EQ(waits + 1, count(MetricStage::SEARCH_QUEUE_WAIT));
  EXPECT_EQ(bodies + 2, count(MetricStage::SEARCH_EXECUTION));
}

} // namespace luxir::test
