// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "luxir/search/OrdMap.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/HyperLogLog.h"
#include "luxir/util/SketchState.h"
#include "luxir/util/TDigest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class SketchStateTest : public LuxirTest {};

std::string base64(std::string_view bytes) {
  static constexpr std::string_view ALPHABET =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  uint32_t bits = 0;
  int pending = 0;
  for (char c : bytes) {
    bits = (bits << 8) | (uint8_t)c;
    pending += 8;
    while (pending >= 6) {
      pending -= 6;
      out += ALPHABET[(bits >> pending) & 63];
    }
  }
  if (pending > 0) out += ALPHABET[(bits << (6 - pending)) & 63];
  while (out.size() % 4 != 0) out += '=';
  return out;
}

std::string stateBytes(const api::Val& value) {
  const auto* bytes = std::get_if<::hpp_proto::bytes_view>(&value.kind);
  if (bytes == nullptr) {
    ADD_FAILURE() << "expected a serialized state";
    return {};
  }
  return std::string((const char*)bytes->data(), bytes->size());
}

const api::Val& opValue(const LocalReq& req, std::string_view name) {
  static const api::Val missing;
  const auto* found = req.responses.empty() ? nullptr : req.responses[0]->proto.ops.find(name);
  const api::Val* value = found ? &**found : nullptr;
  if (value == nullptr) {
    std::string names;
    if (!req.responses.empty()) {
      for (const auto& [key, op] : req.responses[0]->proto.ops) names += std::string(key) + " ";
    }
    ADD_FAILURE() << "no op " << name << "; ops: " << names;
    return missing;
  }
  return *value;
}

std::string state(const LocalReq& req, std::string_view op) { return stateBytes(opValue(req, op)); }

// Runs ops whose expressions read the $s variable, bound to `states`.
LocalReqHandle mergeRequest(CollectionHelper& helper, std::string_view collection,
                                       const std::vector<std::string>& states,
                                       const std::vector<std::pair<std::string, std::string>>& ops) {
  std::string vars = "[";
  for (size_t i = 0; i < states.size(); i++) {
    if (i) vars += ",";
    vars += states[i].empty() ? "null" : "\"" + base64(states[i]) + "\"";
  }
  vars += "]";
  std::string json = R"j({"ops":{)j";
  for (size_t i = 0; i < ops.size(); i++) {
    if (i) json += ",";
    json += "\"" + ops[i].first + R"j(":{"expr_op":{"expr":")j" + ops[i].second
        + R"j(","vars":{"s":)j" + vars + "}}}";
  }
  json += "}}";
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(json, req->rawRequest(), req->mr);
  req->collection(collection);
  req->execute(-1);
  return req;
}

std::string digestState(std::span<const double> values, double compression,
                        uint8_t domain = sketch_state::DIGEST_NUMBER) {
  TDigest digest(compression);
  for (double value : values) digest.add(value);
  std::string bytes;
  sketch_state::writeDigest(bytes, digest, domain);
  return bytes;
}

std::string mergeDigests(std::span<const std::string> states) {
  sketch_state::DigestMerger merger;
  for (const auto& bytes : states) merger.add(bytes);
  TDigest digest = merger.finish();
  std::string out;
  sketch_state::writeDigest(out, digest, *merger.domain);
  return out;
}

std::string distinctState(std::span<const uint64_t> hashes, int64_t threshold,
                          sketch_state::DistinctDomain domain = {sketch_state::LANE_INTEGER, 0}) {
  HyperLogLog sketch(threshold);
  for (uint64_t hash : hashes) sketch.add(hash);
  std::string bytes;
  sketch_state::writeDistinct(bytes, sketch, domain);
  return bytes;
}

std::string mergeDistinct(std::span<const std::string> states) {
  sketch_state::DistinctMerger merger;
  for (const auto& bytes : states) merger.add(bytes);
  std::string out;
  sketch_state::writeDistinct(out, merger.finish(), *merger.domain);
  return out;
}

double quantile(std::string_view bytes, double q) {
  sketch_state::DigestMerger merger;
  merger.add(bytes);
  TDigest digest = merger.finish();
  digest.finish();
  return digest.quantile(q);
}

} // namespace

TEST_F(SketchStateTest, statesMergeToTheSingleRunResult) {
  // Two collections with different term dictionaries, and one holding both.
  CollectionHelper left("sketch_left"), right("sketch_right"), both("sketch_both");
  std::mt19937_64 random(7);
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> leftDocs, rightDocs;
    for (int i = 0; i < 90; i++) {
      bool toLeft = random() % 2 == 0;
      auto doc = flatdoc("id", std::to_string(segment * 1000 + i),
          "user_s", "u" + std::to_string((toLeft ? 0 : 40) + random() % 120),
          "n_i", (int64_t)(random() % 150), "x_d", (double)(random() % 1000) / 8.0,
          "cat_s", i % 3 == 0 ? "a" : "b");
      (toLeft ? leftDocs : rightDocs).push_back(doc);
    }
    left.indexAll(leftDocs, UpdateMessage::COMMIT);
    right.indexAll(rightDocs, UpdateMessage::COMMIT);
    both.indexAll(leftDocs, UpdateMessage::COMMIT);
    both.indexAll(rightDocs, UpdateMessage::COMMIT);
  }
  auto run = [](CollectionHelper& helper, std::string_view name) {
    auto req = localReq(helper.getSearchEngine());
    auto& root = req->collection(name);
    root.expr("users", "cardinality_state(user_s)");
    root.expr("users_dense", "cardinality_state(user_s, 0)");
    root.expr("users_10", "cardinality_state(user_s, 10)");
    root.expr("numbers", "cardinality_state(n_i)");
    root.expr("numbers_dense", "cardinality_state(n_i, 0)");
    root.expr("latency", "percentile_state(x_d)");
    root.expr("p90", "percentile(x_d, 90)");
    root.expr("distinct_numbers", "cardinality(n_i, 0)");
    root.expr("distinct_users", "cardinality(user_s, 40000)");
    root.facet("cats", "cat_s").limit(-1).expr("users", "cardinality_state(user_s)")
        .expr("exact", "cardinality(user_s, 40000)");
    req->execute(-1);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    // Only the string ops' term hash tables (8 bytes per user_s ordinal
    // each) stay charged until the request is destroyed.
    size_t table = (size_t)helper.getIndexWriter()->snapshots.readers.getReader()
        ->getOrdMap("user_s")->numOrds() * 8;
    EXPECT_GT(req->memoryTracker.bytes(), 0u);
    EXPECT_EQ(0u, req->memoryTracker.bytes() % table);
    return req;
  };
  auto l = run(left, "sketch_left");
  auto r = run(right, "sketch_right");
  auto all = run(both, "sketch_both");
  {
    // Without the ordinal bitset, string states past the threshold hash
    // batches of buffered ordinals: the same state.
    SearchOverridesGuard guard(disableCardinalityOrdSetsForTests);
    disableCardinalityOrdSetsForTests = true;
    auto buffered = run(both, "sketch_both");
    for (std::string op : {"users", "users_dense", "users_10"}) {
      EXPECT_EQ(state(*all, op), state(*buffered, op)) << op;
    }
  }

  for (std::string op : {"users", "users_dense", "users_10", "numbers", "numbers_dense"}) {
    auto merged = mergeRequest(both, "sketch_both", {state(*l, op), state(*r, op)},
        {{"state", "cardinality_merge_state($s)"}, {"count", "cardinality_merge($s)"}});
    ASSERT_TRUE(merged->ok()) << merged->errorMsg();
    EXPECT_EQ(state(*all, op), state(*merged, "state")) << op;
    if (op == "numbers_dense") {
      EXPECT_EQ(all->scalar<int64_t>("distinct_numbers"), merged->scalar<int64_t>("count"));
    }
    if (op == "users") {
      EXPECT_EQ(all->scalar<int64_t>("distinct_users"), merged->scalar<int64_t>("count"));
    }
  }

  // Under 500 values the digests are exact, so the merge reproduces percentile().
  auto merged = mergeRequest(both, "sketch_both", {state(*l, "latency"), state(*r, "latency")},
      {{"p90", "percentile_merge($s, 90)"}, {"state", "percentile_merge_state($s)"},
       {"spread", "percentile_merge($s, 100) - percentile_merge($s, 0) + 0 * sum(n_i)"}});
  ASSERT_TRUE(merged->ok()) << merged->errorMsg();
  EXPECT_DOUBLE_EQ(all->scalar<double>("p90"), merged->scalar<double>("p90"));
  EXPECT_EQ(state(*all, "latency"), state(*merged, "state"));
  EXPECT_GT(merged->scalar<double>("spread"), 0.0);

  const auto* facet = opValue(*all, "cats").facetResult();
  ASSERT_NE(nullptr, facet);
  const auto& users = std::get<api::ArrVal>(facet->ops.at("users")->kind).v;
  const auto& exact = std::get<api::ArrVal>(facet->ops.at("exact")->kind).v;
  ASSERT_EQ(2u, users.size());
  for (size_t i = 0; i < users.size(); i++) {
    sketch_state::DistinctMerger merger;
    merger.add(stateBytes(users[i]));
    EXPECT_EQ(exact[i].asInt(), merger.finish().estimate());
  }
}

TEST_F(SketchStateTest, mergeFunctionsHandleNullsEmptyInputsAndBuckets) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "a", "n_i", 1, "cat_s", "x"),
                   flatdoc("id", "b", "n_i", 2, "cat_s", "y")}, UpdateMessage::COMMIT);
  std::vector<uint64_t> hashes{HyperLogLog::mix(1), HyperLogLog::mix(7)};
  std::string count = distinctState(hashes, 3000);
  auto req = mergeRequest(helper, "main", {"", count, ""},
      {{"count", "cardinality_merge($s) * 2"}, {"state", "cardinality_merge_state($s)"}});
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(4, req->scalar<int64_t>("count"));
  EXPECT_EQ(count, state(*req, "state"));

  auto empty = mergeRequest(helper, "main", {},
      {{"count", "cardinality_merge($s)"}, {"p", "percentile_merge($s, 50)"},
       {"state", "percentile_merge_state($s)"}});
  ASSERT_TRUE(empty->ok()) << empty->errorMsg();
  EXPECT_EQ(0, empty->scalar<int64_t>("count"));
  EXPECT_TRUE(opValue(*empty, "p").isNull());
  EXPECT_TRUE(opValue(*empty, "state").isNull());

  // Under a facet the merge is the same constant in every bucket.
  auto facet = localReq(helper.getSearchEngine());
  parseQueryRequest(R"j({"ops":{"cats":{"field_facet":{"field":"cat_s","ops":{
      "m":{"expr_op":{"expr":"cardinality_merge($s) + sum(n_i)","vars":{"s":")j"
      + base64(count) + R"j("}}}}}}}})j", facet->rawRequest(), facet->mr);
  facet->collection("main");
  facet->execute(-1);
  ASSERT_TRUE(facet->ok()) << facet->errorMsg();
  const auto& values = std::get<api::ArrVal>(opValue(*facet, "cats").facetResult()->ops.at("m")->kind).v;
  ASSERT_EQ(2u, values.size());
  EXPECT_EQ(3, values[0].asInt());
  EXPECT_EQ(4, values[1].asInt());
  auto parseError = [&](std::string_view json, std::string_view expected) {
    auto bad = localReq(helper.getSearchEngine());
    parseQueryRequest(json, bad->rawRequest(), bad->mr);
    bad->collection("main");
    bad->execute(-1);
    ASSERT_FALSE(bad->ok()) << json;
    EXPECT_NE(std::string::npos, bad->errorMsg().find(expected)) << bad->errorMsg();
  };
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"cardinality_merge($s)","vars":{"s":"!!"}}}}})j",
             "not valid base64");
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"cardinality_merge($s)","vars":{"s":5}}}}})j",
             "states must be bytes");
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"cardinality_merge(n_i)"}}}})j",
             "takes its states as a $variable");
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"percentile_merge($s, 101)","vars":{"s":[]}}}}})j",
             "percent must be finite");
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"cardinality_merge_state($s) + 1","vars":{"s":[]}}}}})j",
             "must be the whole expression");
  parseError(R"j({"ops":{"m":{"expr_op":{"expr":"percentile_merge($s, 50)","vars":{"s":")j"
             + base64(count) + R"j("}}}}})j", "not a percentile state");
}

TEST_F(SketchStateTest, mergeMemoryIsChargedToTheRequest) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "a", "n_i", 1)}, UpdateMessage::COMMIT);
  // 40 dense states of 4 KB registers each: about 160 KB decoded.
  std::vector<std::string> states;
  std::vector<uint64_t> hashes;
  for (uint64_t i = 0; i < 5000; i++) hashes.push_back(HyperLogLog::mix(i));
  for (int i = 0; i < 40; i++) states.push_back(distinctState(hashes, 3000));
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  forcedRequestMemoryMaxBytes = 64 * 1024;
  auto small = mergeRequest(helper, "main", states, {{"m", "cardinality_merge($s)"}});
  ASSERT_FALSE(small->ok());
  EXPECT_NE(std::string::npos, small->errorMsg().find("aggregate state merge")) << small->errorMsg();
  forcedRequestMemoryMaxBytes = 4 * 1024 * 1024;
  auto large = mergeRequest(helper, "main", states, {{"m", "cardinality_merge($s)"}});
  ASSERT_TRUE(large->ok()) << large->errorMsg();
  EXPECT_NEAR(5000.0, (double)large->scalar<int64_t>("m"), 250.0);
  EXPECT_GT(large->memoryTracker.peak(), 40u * 4096);
  EXPECT_EQ(0u, large->memoryTracker.bytes());
}

TEST_F(SketchStateTest, valueDomainsDoNotMix) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "a", "n_i", 5, "x_d", 5.0, "s_s", "5", "t_dt", "2024-01-01T00:00:00Z"),
                   flatdoc("id", "b", "n_i", 6, "x_d", 6.0, "s_s", "6", "t_dt", "2024-01-02T00:00:00Z")},
                  UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("int", "cardinality_state(n_i)");
  root.expr("double", "cardinality_state(x_d)");
  root.expr("term", "cardinality_state(s_s)");
  root.expr("int_expr", "cardinality_state(n_i + 0)");
  root.expr("date", "cardinality_state(t_dt)");
  root.expr("digest", "percentile_state(x_d)");
  root.expr("date_digest", "percentile_state(t_dt)");
  root.expr("p50", "percentile(t_dt, 50)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  auto mergeError = [&](std::vector<std::string> states, std::string_view expr) {
    auto merged = mergeRequest(helper, "main", states, {{"m", std::string(expr)}});
    EXPECT_FALSE(merged->ok()) << expr;
    EXPECT_NE(std::string::npos, merged->errorMsg().find("different")) << merged->errorMsg();
  };
  mergeError({state(*req, "int"), state(*req, "double")}, "cardinality_merge($s)");
  mergeError({state(*req, "int"), state(*req, "term")}, "cardinality_merge($s)");
  mergeError({state(*req, "int"), state(*req, "date")}, "cardinality_merge($s)");
  mergeError({state(*req, "digest"), state(*req, "date_digest")}, "percentile_merge($s, 50)");

  // An integer expression shares the integer column's domain and hashes.
  auto same = mergeRequest(helper, "main", {state(*req, "int"), state(*req, "int_expr")},
                           {{"m", "cardinality_merge($s)"}});
  ASSERT_TRUE(same->ok()) << same->errorMsg();
  EXPECT_EQ(2, same->scalar<int64_t>("m"));

  // A date digest merges to a date percentile in the field's unit.
  auto dates = mergeRequest(helper, "main", {state(*req, "date_digest")},
                            {{"m", "percentile_merge($s, 50)"}});
  ASSERT_TRUE(dates->ok()) << dates->errorMsg();
  const api::Val& single = opValue(*req, "p50");
  const api::Val& merged = opValue(*dates, "m");
  ASSERT_EQ(single.kind.index(), merged.kind.index());
  if (const auto* text = std::get_if<std::string_view>(&single.kind)) {
    EXPECT_EQ(*text, std::get<std::string_view>(merged.kind));
  } else {
    EXPECT_EQ(single.asDouble(), merged.asDouble());
  }
}

TEST_F(SketchStateTest, digestMergeIsDeterministicAndKeepsTheCoarserCompression) {
  std::mt19937_64 random(11);
  std::lognormal_distribution<double> values(3.0, 1.0);
  std::vector<std::vector<double>> parts(5);
  std::vector<double> all;
  for (size_t i = 0; i < parts.size(); i++) {
    for (int j = 0; j < 3000 + 500 * (int)i; j++) {
      parts[i].push_back(values(random));
      all.push_back(parts[i].back());
    }
  }
  std::vector<std::string> states;
  for (size_t i = 0; i < parts.size(); i++) {
    states.push_back(digestState(parts[i], i % 2 == 0 ? 100 : 200));
  }
  // One N-way merge depends only on the set of states.
  std::string reference = mergeDigests(states);
  std::vector<size_t> order(states.size());
  std::iota(order.begin(), order.end(), 0);
  for (int round = 0; round < 10; round++) {
    std::shuffle(order.begin(), order.end(), random);
    std::vector<std::string> shuffled;
    for (size_t i : order) shuffled.push_back(states[i]);
    EXPECT_EQ(reference, mergeDigests(shuffled));
  }
  double compression;
  std::memcpy(&compression, reference.data() + 4, sizeof compression);
  EXPECT_EQ(100.0, compression);

  // Grouped merges agree within the sketch's rank error.
  std::sort(all.begin(), all.end());
  auto rankOf = [&](double value) {
    return (double)(std::upper_bound(all.begin(), all.end(), value) - all.begin()) / (double)all.size();
  };
  std::string left = mergeDigests(std::vector<std::string>{
      mergeDigests(std::vector<std::string>{states[0], states[1]}), states[2], states[3], states[4]});
  std::string right = mergeDigests(std::vector<std::string>{
      states[0], mergeDigests(std::vector<std::string>{states[1], states[2]}),
      mergeDigests(std::vector<std::string>{states[3], states[4]})});
  for (double q : {0.01, 0.25, 0.5, 0.9, 0.99}) {
    for (const auto& merged : {reference, left, right}) {
      EXPECT_NEAR(q, rankOf(quantile(merged, q)), 0.01) << q;
    }
  }
  EXPECT_EQ(all.front(), quantile(left, 0.0));
  EXPECT_EQ(all.back(), quantile(right, 1.0));

  // Exact states stay exact while the union is below 5 x the smaller
  // compression, for any grouping.
  std::vector<double> a{3, 1, 2}, b{10, 0.5}, c{7};
  std::vector<std::string> small{digestState(a, 20), digestState(b, 1000), digestState(c, 100)};
  std::string exact = mergeDigests(small);
  EXPECT_EQ(exact, mergeDigests(std::vector<std::string>{
      mergeDigests(std::vector<std::string>{small[2], small[0]}), small[1]}));
  EXPECT_EQ(digestState(std::vector<double>{3, 1, 2, 10, 0.5, 7}, 20), exact);
  EXPECT_DOUBLE_EQ(2.5, quantile(exact, 0.5));

  // Exact states that together hold more raw values than a digest buffers:
  // still a function of the set of states, with exact extremes.
  std::vector<std::string> raws;
  std::vector<double> every;
  for (int i = 0; i < 3; i++) {
    std::vector<double> part;
    for (int j = 0; j < 4000; j++) part.push_back(values(random));
    every.insert(every.end(), part.begin(), part.end());
    raws.push_back(digestState(part, 1000));
    ASSERT_EQ(sketch_state::FORM_VALUES, (uint8_t)raws.back()[3]);
  }
  std::string large = mergeDigests(raws);
  EXPECT_EQ(sketch_state::FORM_SKETCH, (uint8_t)large[3]);
  EXPECT_EQ(large, mergeDigests(std::vector<std::string>{raws[2], raws[0], raws[1]}));
  std::sort(every.begin(), every.end());
  EXPECT_EQ(every.front(), quantile(large, 0.0));
  EXPECT_EQ(every.back(), quantile(large, 1.0));
  double median = quantile(large, 0.5);
  EXPECT_NEAR(0.5, (double)(std::upper_bound(every.begin(), every.end(), median) - every.begin())
                       / (double)every.size(), 0.005);
}

TEST_F(SketchStateTest, distinctMergeIsCommutativeAssociativeAndFoldsPrecision) {
  std::mt19937_64 random(3);
  std::vector<uint64_t> all;
  std::vector<std::vector<uint64_t>> parts(4);
  for (size_t i = 0; i < parts.size(); i++) {
    size_t count = i == 0 ? 60 : 2000 * i;
    for (size_t j = 0; j < count; j++) {
      // Overlapping ranges: duplicates across parts.
      uint64_t value = random() % 6000;
      parts[i].push_back(HyperLogLog::mix(value));
      all.push_back(HyperLogLog::mix(value));
    }
  }
  std::vector<int64_t> thresholds{100, 3000, 40000, 1000};
  std::vector<std::string> states;
  for (size_t i = 0; i < parts.size(); i++) states.push_back(distinctState(parts[i], thresholds[i]));

  // The smallest threshold wins: the same registers as one sketch over all.
  std::string reference = distinctState(all, 100);
  std::vector<size_t> order{0, 1, 2, 3};
  do {
    std::vector<std::string> permuted;
    for (size_t i : order) permuted.push_back(states[i]);
    EXPECT_EQ(reference, mergeDistinct(permuted));
  } while (std::next_permutation(order.begin(), order.end()));
  EXPECT_EQ(reference, mergeDistinct(std::vector<std::string>{
      mergeDistinct(std::vector<std::string>{states[3], states[1]}),
      mergeDistinct(std::vector<std::string>{states[2], states[0]})}));

  // Exact states stay exact up to the smallest threshold.
  std::vector<uint64_t> x{HyperLogLog::mix(1), HyperLogLog::mix(2)};
  std::vector<uint64_t> y{HyperLogLog::mix(2), HyperLogLog::mix(3)};
  std::vector<uint64_t> xy{HyperLogLog::mix(1), HyperLogLog::mix(2), HyperLogLog::mix(3)};
  EXPECT_EQ(distinctState(xy, 3), mergeDistinct(std::vector<std::string>{
      distinctState(x, 3000), distinctState(y, 3)}));
  EXPECT_EQ(distinctState(xy, 2), mergeDistinct(std::vector<std::string>{
      distinctState(x, 2), distinctState(y, 3000)}));
}

TEST_F(SketchStateTest, malformedStatesAreErrors) {
  std::vector<double> values{1, 2, 3};
  std::string raw = digestState(values, 100);
  TDigest big(20);
  for (int i = 0; i < 300; i++) big.add((double)(i % 37));
  std::string centroids;
  sketch_state::writeDigest(centroids, big, sketch_state::DIGEST_NUMBER);
  std::vector<uint64_t> hashes{HyperLogLog::mix(1), HyperLogLog::mix(2)};
  std::string exact = distinctState(hashes, 10);
  std::vector<uint64_t> many;
  for (uint64_t i = 0; i < 100; i++) many.push_back(HyperLogLog::mix(i));
  std::string dense = distinctState(many, 10);
  ASSERT_EQ(sketch_state::DISTINCT_HEADER_BYTES + 16u, dense.size());

  auto digestError = [](std::string bytes, std::string_view expected) {
    sketch_state::DigestMerger merger;
    try {
      merger.add(bytes);
      ADD_FAILURE() << "accepted: " << expected;
    } catch (const sketch_state::StateError& error) {
      EXPECT_NE(std::string::npos, std::string(error.what()).find(expected)) << error.what();
    }
    EXPECT_TRUE(merger.empty());
  };
  auto distinctError = [](std::string bytes, std::string_view expected) {
    sketch_state::DistinctMerger merger;
    try {
      merger.add(bytes);
      ADD_FAILURE() << "accepted: " << expected;
    } catch (const sketch_state::StateError& error) {
      EXPECT_NE(std::string::npos, std::string(error.what()).find(expected)) << error.what();
    }
  };
  auto putDouble = [](std::string bytes, size_t at, double value) {
    std::memcpy(bytes.data() + at, &value, sizeof value);
    return bytes;
  };
  auto putByte = [](std::string bytes, size_t at, uint8_t value) {
    bytes[at] = (char)value;
    return bytes;
  };
  digestError(raw.substr(0, 31), "truncated");
  digestError(raw.substr(0, raw.size() - 1), "length");
  digestError(raw + std::string(8, '\0'), "length");
  digestError(putByte(raw, 0, 2), "version 2");
  digestError(putByte(raw, 1, 2), "not a percentile state");
  digestError(putByte(raw, 2, 9), "domain");
  digestError(putByte(raw, 3, 7), "form");
  digestError(putDouble(raw, 4, 0.0), "compression");
  digestError(putDouble(raw, 4, std::nan("")), "compression");
  digestError(putDouble(raw, 12, 4.0), "bounds");
  digestError(putDouble(raw, 20, std::numeric_limits<double>::infinity()), "bounds");
  digestError(putDouble(raw, 32, std::nan("")), "values");
  digestError(putDouble(raw, 32, 2.5), "values");  // out of order
  digestError(putDouble(raw, 32, 0.5), "values");  // below min
  digestError(putByte(raw.substr(0, 32), 28, 0), "count");
  size_t weight = 32 + 8;
  digestError(putDouble(centroids, weight, 0.0), "weights");
  digestError(putDouble(centroids, weight, 0.5), "weights");
  digestError(putDouble(centroids, weight, std::nan("")), "weights");
  digestError(putDouble(centroids, weight, 0x1p60), "weights");
  digestError(exact, "not a percentile state");

  distinctError(exact.substr(0, 9), "truncated");
  distinctError(putByte(exact, 0, 0), "version");
  distinctError(putByte(exact, 1, 1), "not a cardinality state");
  distinctError(putByte(exact, 2, 9), "domain");
  distinctError(putByte(exact, 3, 7), "domain");
  distinctError(putByte(exact, 4, 2), "form");
  distinctError(putByte(exact, 5, 18), "precision");
  distinctError(putByte(exact, 8, 0xff), "precision");  // threshold over 40000
  distinctError(exact.substr(0, exact.size() - 8), "length");
  distinctError(putByte(exact, 10, 3), "length");  // n over the stored hashes
  std::string swapped = exact;
  std::swap_ranges(swapped.begin() + 14, swapped.begin() + 22, swapped.begin() + 22);
  distinctError(swapped, "ascending");
  std::string duplicate = exact;
  std::copy(duplicate.begin() + 14, duplicate.begin() + 22, duplicate.begin() + 22);
  distinctError(duplicate, "ascending");
  distinctError(dense.substr(0, dense.size() - 1), "length");
  distinctError(putByte(dense, 10, 63), "register");
  std::string zero = dense;
  std::fill(zero.begin() + 10, zero.end(), '\0');
  distinctError(zero, "empty");
  distinctError(raw, "not a cardinality state");

  // Random corruption never reads out of bounds: each state either parses
  // or is rejected.
  std::mt19937_64 random(5);
  for (const std::string* base : {&raw, &centroids, &exact, &dense}) {
    for (int round = 0; round < 2000; round++) {
      std::string bytes = *base;
      int edits = 1 + (int)(random() % 4);
      for (int edit = 0; edit < edits; edit++) {
        bytes[random() % bytes.size()] = (char)random();
      }
      if (random() % 4 == 0) bytes.resize(random() % (bytes.size() + 16), 'x');
      try {
        if ((*base)[1] == (char)sketch_state::KIND_DIGEST) {
          sketch_state::DigestMerger merger;
          merger.add(bytes);
          TDigest digest = merger.finish();
          digest.finish();
          EXPECT_TRUE(std::isfinite(digest.quantile(0.5)));
        } else {
          sketch_state::DistinctMerger merger;
          merger.add(*base);
          merger.add(bytes);
          EXPECT_GE(merger.finish().estimate(), 0);
        }
      } catch (const sketch_state::StateError&) {
      }
    }
  }

  // HyperLogLog::merge refuses a precision mismatch instead of overrunning.
  HyperLogLog small(10), large(3000);
  large.add(HyperLogLog::mix(1));
  small.add(HyperLogLog::mix(2));
  for (uint64_t i = 0; i < 20; i++) small.add(HyperLogLog::mix(i));
  for (uint64_t i = 0; i < 4000; i++) large.add(HyperLogLog::mix(i));
  EXPECT_THROW(small.merge(large), std::invalid_argument);
}

TEST_F(SketchStateTest, sketchAggregatesTakeEveryValueOfMultiValuedInputs) {
  CollectionHelper helper;
  helper.indexAll({
      flatdoc("id", "a", "n_is", vec_i(1, 2, 3), "x_ds", std::vector<double>{0.5, 4.5}),
      flatdoc("id", "b", "n_is", vec_i(10)),
      flatdoc("id", "c")}, UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& root = req->collection("main");
  root.expr("median", "percentile(n_is, 50)");
  root.expr("rank", "percentile_rank(n_is, 2)");
  root.expr("doubles", "percentile(x_ds, 100)");
  root.expr("computed", "percentile(n_is * 2, 0)");
  root.expr("state", "percentile_state(n_is)");
  root.expr("empty", "percentile_state(missing_i)");
  root.expr("empty_count", "cardinality_state(missing_i)");
  req->execute(-1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  // {1, 2, 3, 10}: the median interpolates between 2 and 3.
  EXPECT_DOUBLE_EQ(2.5, req->scalar<double>("median"));
  EXPECT_DOUBLE_EQ(50, req->scalar<double>("rank"));
  EXPECT_DOUBLE_EQ(4.5, req->scalar<double>("doubles"));
  EXPECT_DOUBLE_EQ(2, req->scalar<double>("computed"));
  EXPECT_EQ(digestState(std::vector<double>{1, 2, 3, 10}, 100), state(*req, "state"));
  EXPECT_TRUE(opValue(*req, "empty").isNull());
  EXPECT_TRUE(opValue(*req, "empty_count").isNull());

  for (auto [json, expected] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {R"j({"ops":{"m":"percentile(s_s, 50)"}})j", "requires a numeric expression"},
           {R"j({"ops":{"m":"percentile_state(s_s)"}})j", "requires a numeric expression"},
           {R"j({"ops":{"m":"cardinality_state(n_i) + 1"}})j", "must be the whole expression"},
           {R"j({"ops":{"m":"percentile_state(n_i, 5)"}})j", "compression must be finite"},
           {R"j({"ops":{"m":"cardinality_state(n_i, 40001)"}})j", "threshold must be an integer"}}) {
    auto bad = localReq(helper.getSearchEngine());
    parseQueryRequest(json, bad->rawRequest(), bad->mr);
    bad->collection("main");
    bad->execute(-1);
    ASSERT_FALSE(bad->ok()) << json;
    EXPECT_NE(std::string::npos, bad->errorMsg().find(expected)) << bad->errorMsg();
  }
}

TEST_F(SketchStateTest, statesRunBesideColumnMetricsAndUnderFacets) {
  CollectionHelper helper;
  std::vector<double> numbers;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 40; i++) {
      int64_t n = (segment * 40 + i) * 7 % 53;
      numbers.push_back((double)n);
      docs.push_back(flatdoc("id", std::to_string(segment * 100 + i), "n_i", n, "g_i", (int64_t)(i % 3),
          "cat_s", i % 3 == 0 ? "a" : i % 3 == 1 ? "b" : "c", "user_s", "u" + std::to_string(n % 11)));
    }
    helper.indexAll(docs, UpdateMessage::COMMIT);
  }
  auto run = [&](const std::string& json) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(-1);
    return req;
  };
  auto digestCount = [](const api::Val& value) {
    sketch_state::DigestMerger merger;
    merger.add(stateBytes(value));
    return (int64_t)merger.finish().count();
  };
  auto distinctCount = [](const api::Val& value) {
    sketch_state::DistinctMerger merger;
    merger.add(stateBytes(value));
    return merger.finish().estimate();
  };

  // Sibling metrics over one column share its walk; states among them match
  // the states of a lone metric.
  auto root = run(R"j({"ops":{"total":"sum(n_i)","values":"value_count(n_i)",
      "digest":"percentile_state(n_i)","again":"percentile_state(n_i)","p50":"percentile(n_i, 50)",
      "distinct":"cardinality_state(n_i)","count":"cardinality(n_i, 40000)"}})j");
  ASSERT_TRUE(root->ok()) << root->errorMsg();
  EXPECT_EQ(80, root->scalar<int64_t>("values"));
  EXPECT_EQ(digestState(numbers, 100), state(*root, "digest"));
  EXPECT_EQ(state(*root, "digest"), state(*root, "again"));
  EXPECT_DOUBLE_EQ(root->scalar<double>("p50"), quantile(state(*root, "digest"), 0.5));
  EXPECT_EQ(root->scalar<int64_t>("count"), distinctCount(opValue(*root, "distinct")));

  std::string users = state(*run(R"j({"ops":{"users":"cardinality_state(user_s)"}})j"), "users");
  std::string ops = R"j("ops":{"total":"sum(n_i)","values":"value_count(n_i)",
      "digest":"percentile_state(n_i)","users":"cardinality_state(user_s)",
      "exact":"cardinality(user_s, 40000)",
      "merged":{"expr_op":{"expr":"cardinality_merge($s)","vars":{"s":")j" + base64(users) + R"j("}}},
      "merged_state":{"expr_op":{"expr":"cardinality_merge_state($s)","vars":{"s":")j"
      + base64(users) + R"j("}}}})j";
  for (std::string facet : {
           R"j("field_facet":{"field":"cat_s","sort":["total desc"],)j",
           R"j("field_facet":{"field":"cat_s","mincount":0,)j",
           R"j("field_facet":{"field":"g_i","sort":["values asc"],)j",
           R"j("range_facet":{"field":"g_i","start":0,"end":3,"gap":1,)j"}) {
    auto req = run(R"j({"ops":{"f":{)j" + facet + ops + "}}}}");
    ASSERT_TRUE(req->ok()) << facet << ": " << req->errorMsg();
    const auto* result = opValue(*req, "f").facetResult();
    ASSERT_NE(nullptr, result) << facet;
    auto column = [&](std::string_view name) -> const auto& {
      return std::get<api::ArrVal>(result->ops.at(name)->kind).v;
    };
    ASSERT_EQ(3u, column("digest").size()) << facet;
    int64_t all = 0;
    for (size_t i = 0; i < 3; i++) {
      EXPECT_EQ(column("values")[i].asInt(), digestCount(column("digest")[i])) << facet;
      EXPECT_EQ(column("exact")[i].asInt(), distinctCount(column("users")[i])) << facet;
      EXPECT_EQ(11, column("merged")[i].asInt()) << facet;
      EXPECT_EQ(users, stateBytes(column("merged_state")[i])) << facet;
      all += column("values")[i].asInt();
    }
    EXPECT_EQ(80, all) << facet;
  }

  // A state is not a sort key.
  for (std::string_view key : {"digest", "merged_state"}) {
    auto bad = run(R"j({"ops":{"f":{"field_facet":{"field":"cat_s","sort":[")j" + std::string(key)
        + R"j( desc"],)j" + ops + "}}}}");
    EXPECT_FALSE(bad->ok()) << key;
  }
}
