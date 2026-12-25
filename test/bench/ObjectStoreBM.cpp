// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/ColdReadTrace.h"
#include "bench/FsObjectFixture.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/OrdMap.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/TestData.h"

#if LUXIR_TEST_BENCHMARKS
#include "bench/luxir_bench.h"
#endif

#include <barrier>
#include <charconv>
#include <cstdlib>
#include <fstream>
#include <future>
#include <latch>
#include <iostream>
#include <glaze/glaze.hpp>

namespace luxir::test {
namespace {

using Clock = FsObjectFixture::Clock;
using Event = FsObjectFixture::Event;
using Operation = FsObjectFixture::Operation;
using Millis = std::chrono::milliseconds;

constexpr std::array<std::string_view, Operation::OPERATIONS> operationNames = {"whole", "probe", "list", "range"};

std::string_view env(const char* name) {
  auto value = std::getenv(name);
  return value ? value : "";
}

struct Case {
  std::string name;
  glz::raw_json request;
  glz::raw_json different;
};

std::vector<Case> loadCases(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot open object-store case file " + path.string());
  std::string text(std::istreambuf_iterator<char>(input), {});
  std::vector<Case> cases;
  auto error = glz::read_json(cases, text);
  if (error || cases.empty()) {
    throw std::runtime_error("invalid object-store cases in " + path.string() + ": " + glz::format_error(error, text));
  }
  for (const auto& entry : cases) {
    if (entry.name.empty() || entry.request.str.empty() || entry.different.str.empty()) {
      throw std::runtime_error("object-store cases need a name, request and different request");
    }
  }
  return cases;
}

class TraceLayer final : public DelegatingDirFactory {
  std::shared_ptr<LogicalTrace> trace;
public:
  TraceLayer(std::unique_ptr<DirectoryFactory> inner, std::shared_ptr<LogicalTrace> trace)
      : DelegatingDirFactory(std::move(inner)), trace(std::move(trace)) {}
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    auto prefix = path.empty() ? std::string() : std::string(path) + '/';
    return std::make_shared<TracedCacheDirectory>(delegate->directory(root, path, std::move(options)),
                                                trace, std::move(prefix));
  }
};

struct Context {
  std::shared_ptr<FsObjectFixture> store;
  std::shared_ptr<LogicalTrace> trace;
};
Context* context = nullptr;

const bool registered = [] {
  auto& registry = StorageRegistry::global();
  registry.addBackend("bench_object_fs", [](const StorageContext&) {
    if (!context) throw std::logic_error("no filesystem object fixture");
    return std::make_unique<ObjectDirFactory>(context->store, "bench_object_fs", "fixture");
  });
  registry.addLayer("bench_object_trace", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext&) {
    if (!context) throw std::logic_error("no object request trace");
    return std::make_unique<TraceLayer>(std::move(inner), context->trace);
  });
  return true;
}();

struct Interval {
  uint64_t start;
  uint64_t end;
};

uint64_t coalesce(std::vector<Interval>& intervals) {
  std::ranges::sort(intervals, {}, &Interval::start);
  size_t count = 0;
  for (auto interval : intervals) {
    if (count && interval.start <= intervals[count - 1].end) {
      intervals[count - 1].end = std::max(interval.end, intervals[count - 1].end);
    } else {
      intervals[count++] = interval;
    }
  }
  intervals.resize(count);
  uint64_t bytes = 0;
  for (auto interval : intervals) bytes += interval.end - interval.start;
  return bytes;
}

using TypedIntervals = std::array<std::vector<Interval>, logicalKindNames.size()>;
using Asks = std::map<std::string_view, TypedIntervals>;

std::string_view inferKind(const Event& event, const Asks& asks) {
  if (event.operation == Operation::WHOLE) return "CONTROL";
  if (event.operation != Operation::RANGE) return "METADATA";
  auto found = asks.find(event.file);
  if (found == asks.end()) return "UNKNOWN";
  std::string_view kind;
  for (size_t i = 0; i < found->second.size(); ++i) {
    const auto& intervals = found->second[i];
    // Physical offsets arrive in time order, so this is a random lookup in the coalesced extents.
    auto interval = std::ranges::upper_bound(intervals, event.offset, {}, &Interval::end);
    if (interval == intervals.end() || interval->start >= event.offset + event.length) continue;
    if (!kind.empty()) return "MIXED";
    kind = logicalKindNames[i];
  }
  return kind.empty() ? "UNKNOWN" : kind;
}

struct Summary {
  std::array<uint64_t, Operation::OPERATIONS> requests = {};
  uint64_t fetched = 0;
  uint64_t asked = 0;  // Sum of typed checks, including cache hits.
  uint64_t unique = 0; // Union of typed ranges within each file.
  size_t chain = 0;
  double elapsedMs = 0;
};

struct PartTotals {
  uint64_t requests = 0;
  uint64_t fetched = 0;
  uint64_t asked = 0;
};

struct TraceRow {
  std::string_view test_case;
  std::string_view phase;
  std::string_view operation;
  std::string_view file;
  std::string_view part;
  uint64_t offset;
  uint64_t length;
  int64_t start_us;
  int64_t end_us;
};

class Measurements {
  Millis delay;
  std::ofstream output;
  std::map<std::pair<std::string_view, std::string_view>, PartTotals> parts;
public:
  size_t opens = 0;
  size_t coldRanges = 0;
  size_t warmRequests = 0;
  double seconds = 0;

  explicit Measurements(Millis delay, std::string_view outputPath) : delay(delay) {
    if (!outputPath.empty()) {
      output.open(std::filesystem::path(outputPath));
      if (!output) throw std::runtime_error("cannot write object-store trace " + std::string(outputPath));
    }
  }

  Summary capture(Context& context, std::string_view name, std::string_view phase,
                  Clock::time_point start, Clock::time_point end) {
    auto events = context.store->takeEvents();
    auto asks = context.trace->entries();
    Summary result;
    result.elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();
    seconds += result.elapsedMs / 1000;
    Asks byFile;
    for (const auto& [file, extent, kind, input] : asks) {
      auto i = (size_t)kind;
      byFile[file][i].push_back({extent.offset(), extent.end()});
      result.asked += extent.length();
      parts[{phase, logicalKindNames[i]}].asked += extent.length();
    }
    for (auto& [file, typed] : byFile) {
      std::vector<Interval> all;
      for (auto& intervals : typed) {
        coalesce(intervals);
        all.insert(all.end(), intervals.begin(), intervals.end());
      }
      result.unique += coalesce(all);
    }

    // Earliest finish gives the maximum nonoverlapping chain, even when the slots finish out of order.
    std::ranges::sort(events, {}, &Event::end);
    auto finish = Clock::time_point::min();
    std::string line;
    for (const auto& event : events) {
      if (event.start >= finish) {
        ++result.chain;
        finish = event.end;
      }
      ++result.requests[event.operation];
      result.fetched += event.length;
      auto kind = inferKind(event, byFile);
      auto& part = parts[{phase, kind}];
      ++part.requests;
      part.fetched += event.length;
      if (output.is_open()) {
        auto micros = [&](Clock::time_point point) {
          return std::chrono::duration_cast<std::chrono::microseconds>(point - start).count();
        };
        TraceRow row = {name, phase, operationNames[event.operation], event.file, kind,
                        event.offset, event.length, micros(event.start), micros(event.end)};
        if (glz::write_json(row, line) || !(output << line << '\n')) {
          throw std::runtime_error("cannot write object-store trace record");
        }
      }
    }
    context.trace->clear();
    if (phase == "open") opens += events.size();
    if (phase == "cold") coldRanges += result.requests[Operation::RANGE];
    if (phase == "warm") warmRequests += events.size();
    return result;
  }

  std::string format(const Summary& s) const {
    auto ratio = s.elapsedMs / delay.count();
    return std::format("{}/{}/{}/{} {:>9} {:>10} {:>9} {:>3} {:>6.2f} {:+6.2f}",
                       s.requests[0], s.requests[1], s.requests[2], s.requests[3],
                       s.fetched, s.asked, s.unique, s.chain, ratio, ratio - s.chain);
  }

  void printParts() const {
    using Row = std::pair<std::pair<std::string_view, std::string_view>, PartTotals>;
    std::vector<Row> rows(parts.begin(), parts.end());
    std::ranges::stable_sort(rows, std::greater(), [](const auto& row) { return row.second.fetched; });
    std::cout << "\nBy part kind (largest fetched bytes first)\n"
                 "phase     part           requests      fetched         asked\n";
    for (const auto& [key, total] : rows) {
      std::cout << std::format("{:<8} {:<14} {:>9} {:>12} {:>13}\n",
                               key.first, key.second, total.requests, total.fetched, total.asked);
    }
  }
};

struct CaseOptions {
  std::filesystem::path file = testDataPath("object-store-requests.json");
  std::string_view cache = "256MiB";
  std::string_view tenant;
  std::string_view collection;
  uint64_t bytesPerSecond = 0; // Range bandwidth of the fixture store; zero is unlimited.
};

CaseOptions externalCases() {
  CaseOptions options;
  if (auto file = env("LUXIR_OBJECT_CASES"); !file.empty()) options.file = std::filesystem::path(file);
  else if (std::filesystem::exists("test/bench/object-store-requests.json")) options.file = "test/bench/object-store-requests.json";
  if (auto cache = env("LUXIR_OBJECT_CACHE_BYTES"); !cache.empty()) options.cache = cache;
  options.tenant = env("LUXIR_OBJECT_TENANT");
  options.collection = env("LUXIR_OBJECT_COLLECTION");
  if (auto rate = env("LUXIR_OBJECT_MB_PER_S"); !rate.empty()) {
    uint64_t value = 0;
    auto [end, error] = std::from_chars(rate.data(), rate.data() + rate.size(), value);
    if (error != std::errc() || end != rate.data() + rate.size()) {
      throw std::invalid_argument("LUXIR_OBJECT_MB_PER_S must be a whole number of MB/s");
    }
    options.bytesPerSecond = value * 1'000'000;
  }
  return options;
}

std::string query(LuxirNode& node, const glz::raw_json& request, const CaseOptions& options) {
  auto req = localReq(node.getSearchEngine());
  std::string error;
  if (!api::read_json(req->rawRequest(), request.str, req->mr, &error)) throw std::runtime_error(error);
  if (!options.tenant.empty()) req->tenant = options.tenant;
  if (!options.collection.empty()) req->collection(options.collection);
  else if (req->rawRequest().collection.empty()) req->collection("main");
  req->execute(-1);
  if (!req->ok()) throw std::runtime_error(req->errorMsg());
  std::string result;
  for (const auto* response : req->responses) {
    if (hasError(response->proto)) throw std::runtime_error(errorMessage(response->proto));
    result += renderSearchResponseBody(response->proto);
    result += '\n';
  }
  return result;
}

void runCases(const std::filesystem::path& path, Millis delay, const CaseOptions& options, Measurements& measurements) {
  std::cout << "\nObject request counts over " << path << " with delay " << delay.count() << " ms";
  if (options.bytesPerSecond) std::cout << " and " << options.bytesPerSecond / 1'000'000 << " MB/s";
  std::cout << "\nPhase columns: whole/probe/list/range fetched asked unique chain elapsed/delay delta\n";
  for (const auto& test : loadCases(options.file)) {
    Context state = {std::make_shared<FsObjectFixture>(path, delay, options.bytesPerSecond),
                     std::make_shared<LogicalTrace>()};
    auto* saved = std::exchange(context, &state);
    auto restore = scope_guard([&] { context = saved; });
    LuxirConfig config;
    config.read_only = true;
    config.store.backend = "bench_object_fs";
    config.store.layers = {"cache", "bench_object_trace"};
    config.store.options["cache"]["bytes"] = options.cache;

    try {
      auto start = Clock::now();
      LuxirNode reader(config, LuxirNode::Mode::PULL);
      auto open = measurements.capture(state, test.name, "open", start, Clock::now());
      auto measure = [&](std::string_view phase, const glz::raw_json& request) {
        auto before = Clock::now();
        auto answer = query(reader, request, options);
        auto end = Clock::now();
        return std::pair(measurements.capture(state, test.name, phase, before, end), std::move(answer));
      };
      auto [cold, answer] = measure("cold", test.request);
      auto [warm, repeat] = measure("warm", test.request);
      if (answer != repeat) throw std::runtime_error("warm answer differs from cold answer");
      auto [different, changed] = measure("different", test.different);
      std::cout << std::format("{:<22} open {} | cold {} | warm {} | different {}\n", test.name,
          measurements.format(open), measurements.format(cold), measurements.format(warm), measurements.format(different));
    } catch (const std::exception& error) {
      throw std::runtime_error("object-store case " + test.name + ": " + error.what());
    }
  }
  measurements.printParts();
}

Millis externalDelay() {
  auto setting = env("LUXIR_OBJECT_DELAY_MS");
  if (setting.empty()) return Millis(25);
  int value = 0;
  auto [end, error] = std::from_chars(setting.data(), setting.data() + setting.size(), value);
  if (error != std::errc() || end != setting.data() + setting.size() || value <= 0) {
    throw std::invalid_argument("LUXIR_OBJECT_DELAY_MS must be a positive integer");
  }
  return Millis(value);
}

void generateIndex(const std::filesystem::path& path) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.index.merge_factor = 20;
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  CollectionHelper collection(writer);
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.type = api::FieldDef::FieldClass::TEXT;
  body.stored = false;
  schema.analyzer(body, "whitespace");
  auto& number = schema.field("number_i");
  number.type = api::FieldDef::FieldClass::INT;
  number.index = api::FieldDef::IndexMode::RANGE;
  auto& payload = schema.field("payload");
  payload.type = api::FieldDef::FieldClass::TEXT;
  payload.index = api::FieldDef::IndexMode::NONE;
  payload.multi = api::FieldDef::MultiMode::SINGLE;
  payload.stored = true;
  schema.set(collection.collection());

  constexpr std::array groups = {"red", "green", "blue"};
  SplitMix64 words(0);
  for (int first = 0; first < 1024; first += 512) {
    std::vector<Doc> docs;
    for (int id = first; id < first + 512; ++id) {
      std::string text = "common";
      if (id % 4 != 0) text += " alpha";
      if (id % 5 != 0) text += " beta";
      text += " gamma";
      if (id % 101 == 1) text += " needle";
      if (id % 103 == 2) text += " pin";
      std::string stored;
      for (int word = 0; word < 64; ++word) std::format_to(std::back_inserter(stored), "{:016x}", words());
      docs.push_back(flatdoc("id", std::format("doc{:04}", id), "body_w", std::move(text),
                             "group_s", groups[(size_t)id % groups.size()], "number_i", (int64_t)((id * 29) % 1024),
                             "payload", std::move(stored)));
    }
    auto result = collection.indexAll(docs, UpdateMessage::COMMIT);
    if (!result.success || result.total_errors) throw std::runtime_error("could not build object fixture: " + result.error_message);
  }
}

TEST(ObjectStoreCounts, GeneratedIndex) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-object-counts-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  generateIndex(path);
  Millis delay(1);
  Measurements measurements(delay, env("LUXIR_OBJECT_TRACE"));
  runCases(path, delay, {}, measurements);
  EXPECT_GT(measurements.opens, 0u);
  EXPECT_GT(measurements.coldRanges, 0u);
  EXPECT_EQ(measurements.warmRequests, 0u);
}

TEST(ObjectStoreCounts, BandwidthSpacesRangesButNotProbes) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-object-bandwidth-" + newUuid());
  std::filesystem::create_directories(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  constexpr uint64_t piece = 100'000;
  std::ofstream(path / "data", std::ios::binary) << std::string(4 * piece, 'x');
  FsObjectFixture store(path, Millis(1), 4'000'000); // 25 ms per piece.
  class Done final : public ObjectStore::Completion {
    std::latch& finished;
    void complete(std::exception_ptr error) noexcept override {
      EXPECT_FALSE(error);
      auto& latch = finished;
      delete this;
      latch.count_down();
    }
  public:
    explicit Done(std::latch& finished) : finished(finished) {}
  };
  std::latch finished(4);
  std::vector<std::string> buffers(4, std::string(piece, '\0'));
  for (uint64_t i = 0; i < 4; ++i) {
    store.getRange({"data", "", 4 * piece, {i * piece, piece, buffers[i].data()}}, std::make_unique<Done>(finished));
  }
  EXPECT_TRUE(store.probe("data"));
  finished.wait();
  auto events = store.takeEvents();
  ASSERT_EQ(5u, events.size());
  auto first = Clock::time_point::max(), last = Clock::time_point::min(), probed = last;
  for (const auto& event : events) {
    if (event.operation == Operation::PROBE) probed = event.end;
    else {
      first = std::min(first, event.start);
      last = std::max(last, event.end);
    }
  }
  EXPECT_GE(last - first, Millis(100));
  EXPECT_LT(probed, last);
  EXPECT_EQ(std::string(piece, 'x'), buffers[3]);
}

void generateDictionaries(const std::filesystem::path& path, int segments, int terms, bool secondField = false) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.index.merge_factor = 1000;
  LuxirNode writer(config, LuxirNode::Mode::PULL);
  CollectionHelper collection(writer);
  auto index = collection.getIndexWriter();
  SplitMix64 words(0);
  for (int seg = 0; seg < segments; ++seg) {
    auto& inverter = index->obtainInverter();
    auto& id = inverter.getIndexHandler("id");
    auto& name = inverter.getIndexHandler("name_s");
    auto& other = inverter.getIndexHandler("other_s");
    for (int i = 0; i < terms; ++i) {
      auto value = std::format("{:05x}", i * segments + seg);
      for (int word = 0; word < 7; ++word) std::format_to(std::back_inserter(value), "{:016x}", words());
      inverter.startDoc();
      id.index(inverter, std::to_string(i * segments + seg));
      name.index(inverter, value);
      if (secondField) {
        std::ranges::reverse(value);
        other.index(inverter, value);
      }
      inverter.finishDoc();
    }
    index->releaseInverter(inverter, true);
    collection.commit();
  }
}

void readDictionaries(const std::filesystem::path& path, Millis delay, uint64_t cacheBytes, auto&& read) {
  Context state = {std::make_shared<FsObjectFixture>(path, delay), std::make_shared<LogicalTrace>()};
  auto* saved = std::exchange(context, &state);
  auto restore = scope_guard([&] { context = saved; });
  LuxirConfig config;
  config.read_only = true;
  config.store.backend = "bench_object_fs";
  config.store.layers = {"cache", "bench_object_trace"};
  config.store.options["cache"]["bytes"] = std::to_string(cacheBytes);
  LuxirNode node(config, LuxirNode::Mode::PULL);
  auto reader = node.getCollection("main")->getReaderManager().getReader();
  state.store->takeEvents();
  state.trace->clear();
  read(state, node, *reader);
}

TEST(ObjectStoreCounts, FiveDictionariesShareTheInitialRound) {
  constexpr int segments = 5;
  constexpr int terms = 2'000;
  auto path = std::filesystem::temp_directory_path() / ("luxir-object-dictionary-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  generateDictionaries(path, segments, terms);
  Millis delay(5);
  readDictionaries(path, delay, 32 << 20, [&](Context& state, LuxirNode&, IndexReader& reader) {
    ASSERT_EQ(segments, reader.segments().size());
    auto start = Clock::now();
    EXPECT_EQ(segments * terms, reader.getOrdMap("name_s")->numOrds());
    Measurements measurements(delay, {});
    auto result = measurements.capture(state, "dictionary", "small", start, Clock::now());
    std::cout << std::format("Five dictionaries: {} range requests, chain {}\n", result.requests[Operation::RANGE], result.chain);
    EXPECT_GE(result.requests[Operation::RANGE], segments);
    EXPECT_LE(result.requests[Operation::RANGE], 2 * segments);
    EXPECT_LE(result.chain, 2u);
  });
}

TEST(ObjectStoreCounts, LargeDictionaryReadsAheadWithConcurrentPointRead) {
  constexpr int terms = 28'000;
  constexpr uint64_t cacheBytes = 8 << 20;
  auto path = std::filesystem::temp_directory_path() / ("luxir-object-dictionary-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  generateDictionaries(path, 1, terms, true);

  auto count = [&](bool windowed) {
    Millis delay(1);
    Summary result;
    readDictionaries(path, delay, cacheBytes, [&](Context& state, LuxirNode&, IndexReader& reader) {
      ASSERT_EQ(1u, reader.segments().size());
      auto& postings = reader.segments().front().postingsReader();
      auto* field = postings.fieldInfo("name_s");
      ASSERT_TRUE(field && field->terms());
      EXPECT_GT(field->terms()->dictionaryBytes, cacheBytes / 4);
      auto start = Clock::now();
      if (windowed) {
        EXPECT_EQ(terms, reader.getOrdMap("name_s")->numOrds());
      } else {
        // A zero-window cursor exercises one block at a time.
        MemPool pool;
        TermsEnum cursor(pool, postings, *field, TermsEnum::Exact());
        TermsEnum::Scan scan(cursor, 0);
        int count = 0;
        while (cursor.nextTerm(scan)) {
          EXPECT_EQ(1, cursor.docFreq());
          ++count;
        }
        EXPECT_EQ(terms, count);
      }
      Measurements measurements(delay, {});
      result = measurements.capture(state, "dictionary", windowed ? "windowed" : "unwindowed", start, Clock::now());
    });
    return result;
  };
  auto before = count(false);
  auto after = count(true);
  std::cout << std::format("Large dictionary range requests / chain: {} / {} before, {} / {} after\n",
      before.requests[Operation::RANGE], before.chain, after.requests[Operation::RANGE], after.chain);
  EXPECT_LT(after.requests[Operation::RANGE] * 3, before.requests[Operation::RANGE]);
  EXPECT_LT(after.chain * 3, before.chain);

  readDictionaries(path, Millis(3), cacheBytes, [&](Context&, LuxirNode& node, IndexReader& reader) {
    std::barrier start(3);
    auto build = [&](std::string_view field) {
      return std::async(std::launch::async, [&, field] {
        start.arrive_and_wait();
        return reader.getOrdMap(field)->numOrds();
      });
    };
    auto names = build("name_s");
    auto others = build("other_s");
    start.arrive_and_wait();
    auto req = localReq(node.getSearchEngine());
    req->topDocs("hits").matchQuery("id", "10").fields({"id"}).limit(1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    auto docs = req->getDocs("hits");
    ASSERT_EQ(1u, docs.size());
    ASSERT_NE(nullptr, find(docs.front(), "id"));
    EXPECT_EQ("10", std::get<std::string>(*find(docs.front(), "id")));
    EXPECT_EQ(terms, names.get());
    EXPECT_EQ(terms, others.get());
  });
}

TEST(ObjectStoreCounts, FilesystemIndex) {
  auto root = env("LUXIR_OBJECT_INDEX");
  if (root.empty()) GTEST_SKIP() << "set LUXIR_OBJECT_INDEX to a completed FS store";
  auto delay = externalDelay();
  Measurements measurements(delay, env("LUXIR_OBJECT_TRACE"));
  runCases(root, delay, externalCases(), measurements);
}

#if LUXIR_TEST_BENCHMARKS
void BM_ObjectStoreRequests(benchmark::State& state) {
  auto root = env("LUXIR_OBJECT_INDEX");
  if (skipBenchIfDataMissing(state, !root.empty(), "LUXIR_OBJECT_INDEX")) return;
  auto delay = externalDelay();
  for (auto _ : state) {
    Measurements measurements(delay, env("LUXIR_OBJECT_TRACE"));
    runCases(root, delay, externalCases(), measurements);
    state.SetIterationTime(measurements.seconds);
  }
}
TUNING_BENCHMARK(BM_ObjectStoreRequests)->Iterations(1)->UseManualTime();
#endif

} // namespace
} // namespace luxir::test
