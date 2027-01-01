// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include <future>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstddef>
#include <format>
#include <iostream>
#include <memory>
#include <memory_resource>
#include <string>
#include <system_error>
#include <thread>
#include <variant>
#include <vector>
#include <gtest/gtest.h>
#include "plugins/example/ExampleNodeState.h"
#include "test/GrpcClient.h"
#include "oneapi/tbb/task_group.h"
#include "test/GrpcLuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "luxir/server/RequestId.h"
#include "luxir/server/RpcStatus.h"
#include "luxir/util/log.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"

// TODO - use a different logger for RPC stuff some point
// redefine DEBUG to TRACE level which shouldn't currently be logged!
#define GRPC_DEBUG LOG_TRACE
// #define GRPC_DEBUG LOG_DEBUG

using namespace luxir;
using namespace luxir::test;  // HppClientReaderWriter, hppUnaryCall, Reply, rpc::

namespace {

static std::string idString(std::string_view id) {  // request_id, now a proto string
  return std::string(id);
}

} // namespace

class GrpcIndexTest : public GrpcLuxirTest {
public:
  std::shared_ptr<grpc::Channel> channel;

  GrpcIndexTest() {
    channel = getChannel();
  }

  constexpr static std::array<const char*, 6> retrieveFields = {"id", "id_i", "i256_50_i", "s3_256_50_ss", "t_w", "t2_w"};

  // Build a test Doc based on the document number in a completely deterministic way.
  Doc makeDoc(int64_t docnum) {
    Rng r(rng_seed + docnum);
    auto sid = std::to_string(docnum);
    Doc doc;
    doc.push_back({"id", sid});
    doc.push_back({"id_i", docnum});
    if (r.rbool()) {
      doc.push_back({"i256_50_i", (int64_t)(r() & 0xff)});  // 50% of the time as a value between 0 and 255
    }
    if (r.rbool()) {
      size_t n = (size_t)r.rint(1,4); // 1-3 values
      // up to 3 values with 256 unique values 50% of the time.
      std::vector<std::string> arr;
      arr.reserve(n);
      // for sorted-set, we don't want repeated values.
      int curr = 0;
      for (size_t i=0; i<n; i++) {
        curr += r.rint(0, 255/3);
        std::string v;
        v += '0'+i;  // this makes sure the terms will be sorted.  Not a requirement for indexing, but for testing (without sorting).
        v += std::to_string(curr);
        arr.emplace_back(std::move(v));
      }
      if (n == 2) {
        std::swap(arr[0], arr[1]); // mix it up some, just to test that indexing order doesn't matter.
      }
      doc.push_back({"s3_256_50_ss", std::move(arr)});
    }
    doc.push_back({"t_w", std::format("{} {}", sid, "common")});  // unique term + common term
    doc.push_back({"t2_w", std::format("{} {} {}", r.rint(0,10), r.rint(0,100), r.rint(0,1000))});
    return doc;
  }

  //         verifyDoc(startDoc + nReads, docList.columns);
  template <typename FieldMap>
  void verifyDoc(int64_t docnum, const FieldMap& fields, int col=0) {
    size_t row = (size_t)col;
    // if docnum wasn't passed in, get it from the column.
    if (docnum == -1) {
      const auto& id_i = std::get<luxir::api::ColInt>(fields.at("id_i").kind);
      docnum = id_i.v[row];
    }  else {
      const auto& id_i = std::get<luxir::api::ColInt>(fields.at("id_i").kind);
      ASSERT_EQ(docnum, id_i.v[row]);
    }

    Rng r(rng_seed + docnum);
    auto sid = std::to_string(docnum);
    const auto& id = std::get<luxir::api::ColStr>(fields.at("id").kind);
    ASSERT_EQ(sid, id.v[row]);

    auto has_i256_50_i = r.rbool();
    if (fields.contains("i256_50_i")) {
      const auto& i256_50_i = std::get<luxir::api::ColInt>(fields.at("i256_50_i").kind);
      if (has_i256_50_i) {
        ASSERT_EQ((int64_t)(r() & 0xff), i256_50_i.v[row]);
      } else {
        // missing slots hold the column's batch-chosen filler
        ASSERT_EQ(i256_50_i.missing_val, i256_50_i.v[row]);
      }
    } else {
      assert(!has_i256_50_i);
    }

    auto has_s3_256_50ss = r.rbool();
    if (fields.contains("s3_256_50_ss")) {
      size_t n = has_s3_256_50ss ? (size_t)r.rint(1,4) : 0; // expected number of values

      const auto& s3_256_50ss = std::get<luxir::api::ArrArrStr>(fields.at("s3_256_50_ss").kind);
      const auto& arr = s3_256_50ss.v[row].v;
      ASSERT_EQ(n, arr.size());
      int curr = 0;
      for (size_t i=0; i<n; i++) {
        curr += r.rint(0, 255/3);
        std::string v;
        v += '0'+i;  // this makes sure the terms will be sorted.  Not a requirement for indexing, but for testing (without sorting).
        v += std::to_string(curr);
        ASSERT_EQ(v, arr[i]);
      }
    } else {
      assert(!has_s3_256_50ss);
    }

    // t_w and t2_w are TEXT fields, stored by default, returned as col_s.
    if (fields.contains("t_w")) {
      const auto& t_w = std::get<luxir::api::ColStr>(fields.at("t_w").kind);
      ASSERT_EQ(std::format("{} {}", sid, "common"), t_w.v[row]);
    }
    if (fields.contains("t2_w")) {
      auto expected = std::format("{} {} {}", r.rint(0,10), r.rint(0,100), r.rint(0,1000));
      const auto& t2_w = std::get<luxir::api::ColStr>(fields.at("t2_w").kind);
      ASSERT_EQ(expected, t2_w.v[row]);
    }
  }


  void doSingleUpdate(bool commit, int64_t docnum=0, bool waitForMerges=false) {
    Reply<luxir::api::UpdateResponse> response;
    grpc::ClientContext context;

    CollectionHelper::UpdateBuilder b;
    b.collection("main").requestId(std::to_string(docnum));
    if (commit) {
      b.commit(waitForMerges);
    }
    b.add(makeDoc(docnum));

    grpc::Status status = hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response);

    ASSERT_TRUE(status.ok());
    // The unary path fills a caller-supplied response: it must get the same
    // initialization (status, request_id) as an arena-created one.
    ASSERT_EQ(luxir::api::UpdateResponse_::Status::OK, response.msg.status);
    ASSERT_EQ(std::to_string(docnum), idString(response.msg.request_id));
    ASSERT_GT(response.msg.update_version, 0u);
    EXPECT_GT(response.msg.took_us, 0u);
    ASSERT_EQ(commit, !response.msg.commit.empty());
    if (commit) {
      auto snapshot = test::readDurableIndexInfo(*LuxirTest::luxirNode->getCollection("main")->getShard()->getDirectory());
      EXPECT_GT(CommitId::parse(response.msg.commit).index_gen, 0u);
      EXPECT_LE(CommitId::parse(response.msg.commit).index_gen, snapshot->index_gen);
      EXPECT_EQ(CommitId::parse(response.msg.commit).incarnation, snapshot->incarnation);
    }
  }

  int64_t getDocCount() {
    // Read Stream
    grpc::ClientContext rcontext;  // need a new one for each RPC
    HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> rstream(
      channel.get(), rpc::Search, &rcontext);

    // Build the SearchRequest with the LocalReq builder (used only as a builder; we serialize
    // its `proto`, we do not execute locally).
    auto lreq = localReq(luxirNode->getSearchEngine());
    lreq->collection("main").topDocs("q").allQuery().countLimit();

    bool wrote = rstream.Write(lreq->proto);  // lreq stays alive through Write
    EXPECT_TRUE(wrote);

    Reply<luxir::api::SearchResponse> sresponse;
    bool read = rstream.Read(&sresponse);
    EXPECT_TRUE(read);
    const auto& docs = std::get<luxir::api::DocList>(sresponse.msg.ops.at("q")->kind);
    return docs.found ? *docs.found : 0;
  }

  // How we do things here in the client isn't actually ok depending on how the server is implemented and could
  // lead to deadlock if we are insisting on writing more messages and the server is waiting for us to read more.
  // Ideally, a separate thread is used for reading the responses.  This should also increase efficiency/throughput.
  void doStreamingUpdates(Rng& r, int64_t nMessages, int commitPercent, int64_t docnum=-1, int waitForMergesPercent=0) {
    Reply<luxir::api::UpdateResponse> response;
    grpc::ClientContext context;  // need a new one for each RPC

    HppClientReaderWriter<luxir::api::UpdateRequest, luxir::api::UpdateResponse> stream(
      channel.get(), rpc::UpdateStream, &context);

    int nWrites=0;
    int nReads=0;

    for(;;) {
      bool doWrite = nWrites < nMessages;
      bool doRead = nReads < nWrites;

      if (!doWrite && !doRead) {
        // we are done
        break;
      }

      // If we could do a read or a write, randomly select which one
      if (doRead && doWrite) {
        if (r.rbool()) {
          doWrite = false;
        } else {
          doRead = false;
        }
      }

      // if writes are far enough ahead of reads, do a read regardless of the random choice above
      if (nWrites - nReads > 10) {
        doRead = true;
        doWrite = false;
      }

      if (doWrite) {

        CollectionHelper::UpdateBuilder req;
        req.collection("main");
        if (r.rint(0, 100) < commitPercent) {
          bool waitForMerges = r.rint(0, 100) < waitForMergesPercent;
          req.commit(waitForMerges);
        }

        req.add(makeDoc(docnum + nWrites));
        nWrites++;

        /* dump message
        std::cout << "CLIENT REQ docs=1" << std::endl;
         */

        // on last message, randomly use WriteLast or WritesDone
        if (nWrites == nMessages && r.rbool()) {
           stream.WriteLast(req.finish(), grpc::WriteOptions());
           // hmmm, return type of WriteLast is void
        } else {
          bool wrote = stream.Write(req.finish());
          ASSERT_TRUE(wrote);

          // I could also test delaying this call (doing a read inbetween sometimes)
          if (nWrites == nMessages) {
            bool ok = stream.WritesDone();
            ASSERT_TRUE(ok);
          }
        }
      }

      if (doRead) {
        nReads++;
        bool read = stream.Read(&response);
        ASSERT_TRUE(read);
        /*
        std::cout << "CLIENT RESULT status=" << (int)response.msg.status << std::endl;
        */
      }

    } // end for(;;)
  }


  // This version of streaming updates uses a separate reader thread to avoid deadlock that can happen above if we insist on
  // writing more messages and the server is waiting for us to read more.
  void doStreamingUpdates2(Rng& r, int nMessages) {
    Reply<luxir::api::UpdateResponse> response;
    grpc::ClientContext context;  // need a new one for each RPC

    HppClientReaderWriter<luxir::api::UpdateRequest, luxir::api::UpdateResponse> stream(
      channel.get(), rpc::UpdateStream, &context);

    int nWrites=0;
    int nReads=0;

    oneapi::tbb::task_group tg;
    tg.run(
            [&] {
              while (stream.Read(&response)) {
                nReads++;
                if (nReads == nWrites) break;
                /*
                std::cout << "CLIENT RESULT status=" << (int)response.msg.status << std::endl;
                 */
              }
            });

    do {
        nWrites++;

        CollectionHelper::UpdateBuilder req;
        req.collection("main");
        req.add(flatdoc("text1_w", std::string("val1"), "text2_w", std::string("val2"), "int1_i", (int64_t)42));

        /* dump message
        std::cout << "CLIENT REQ docs=1" << std::endl;
         */

        // on last message, randomly use WriteLast or WritesDone
        if (nWrites == nMessages && r.rbool()) {
          stream.WriteLast(req.finish(), grpc::WriteOptions());
          // hmmm, return type of WriteLast is void
        } else {
          bool wrote = stream.Write(req.finish());
          ASSERT_TRUE(wrote);

          // I could also test delaying this call (doing a read inbetween sometimes)
          if (nWrites == nMessages) {
            bool ok = stream.WritesDone();
            ASSERT_TRUE(ok);
          }
        }
    } while (nWrites < nMessages);

    tg.wait();
    EXPECT_EQ(nWrites, nReads);
  }


  void doThreadSafeIndex(int nThreads, int64_t nDocs, int streamingPercent, int commitPercent, int waitForMergesPercent=0) {

    // we use threads here instead of tasks because there was an issue with task_group::wait
    // stealing work that somehow led to a deadlock.
    std::vector<std::unique_ptr<std::thread>> threads(nThreads);

    std::atomic_int64_t docsIndexed = 0;

    for (int i=0; i<nThreads; i++) {
      threads[i] = std::make_unique<std::thread>(
              [=,&docsIndexed,this]{
                Rng r(rng_seed + i);
                // std::cout << "STARTED TEST THREAD " << i <<  " worker=" << exec.this_worker_id() << std::endl;
                for (;;) {
                  bool streaming = r.rint(0, 100) < streamingPercent;
                  // first, reserve our document numbers so we know exactly what will be indexed
                  int64_t sz = streaming ? r.rint(1, 10) : 1;
                  int64_t docnumStart = 0;
                  do {
                    int64_t docnumStart = docsIndexed.load(std::memory_order_relaxed);
                    if (docnumStart + sz >= nDocs) {
                      sz = nDocs - docnumStart;
                      if (sz <= 0) {
                        return;
                      }
                    }
                  } while (!docsIndexed.compare_exchange_weak(docnumStart, docnumStart + sz, std::memory_order_relaxed));

                  if (streaming) {
                    doStreamingUpdates(r, sz, commitPercent, docnumStart, waitForMergesPercent);
                  } else {
                    ASSERT_EQ(sz, 1);
                    bool commit = r.rint(100) < commitPercent;
                    bool waitForMerges = commit && r.rint(100) < waitForMergesPercent;
                    doSingleUpdate(commit, docnumStart, waitForMerges);
                  }
                }
              }
      );
    }

    // wait for all the threads
    for (int i=0; i<nThreads; i++) {
      threads[i]->join();
    }

    // do a final commit
    luxir::test::CollectionHelper ch("main");
    ch.commit();
  }

  using RequestCreator = std::function<void(int64_t docid, luxir::test::LocalReq& req)>;
  using ResponseChecker = std::function<void(int64_t docid, const luxir::api::SearchResponse& response)>;

  void doStreamingSearches(Rng& r, int64_t startDoc, int64_t nMessages, int64_t nDocs, RequestCreator& reqCreator, ResponseChecker& respChecker) {
    Reply<luxir::api::SearchResponse> response;
    grpc::ClientContext context;  // need a new one for each RPC

    HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
      channel.get(), rpc::Search, &context);

    int nWrites=0;
    int nReads=0;
    int additionalReads = 0;

    for(;;) {
      bool doWrite = nWrites < nMessages;
      bool doRead = nReads < nWrites;

      if (!doWrite && !doRead) {
        // we are done
        break;
      }

      // If we could do a read or a write, randomly select which one
      if (doRead && doWrite) {
        if (r.rbool()) {
          doWrite = false;
        } else {
          doRead = false;
        }
      }

      // if writes are far enough ahead of reads, do a read regardless of the random choice above.
      // If the server side implements throttling, we may need to reduce the number of outstanding here.
      if (nWrites - nReads > 10) {
      // if (nWrites - nReads > 0) {  // do completely single-threaded to see if basic code is working
        doRead = true;
        doWrite = false;
      }

      if (doWrite) {
        // Build the request with a fresh LocalReq builder; it must live through the Write.
        auto lreq = localReq(luxirNode->getSearchEngine());
        auto docId = (startDoc + nWrites) % nDocs;
        reqCreator(docId, *lreq);
        nWrites++;

        // on last message, randomly use WriteLast or WritesDone
        if (nWrites == nMessages && r.rbool()) {
          stream.WriteLast(lreq->proto, grpc::WriteOptions());
          // hmmm, return type of WriteLast is void
        } else {
          bool wrote = stream.Write(lreq->proto);
          ASSERT_TRUE(wrote);

          // I could also test delaying this call (doing a read inbetween sometimes)
          if (nWrites == nMessages) {
            bool ok = stream.WritesDone();
            ASSERT_TRUE(ok);
          }
        }
      }

      while (doRead) {
        bool read = stream.Read(&response);
        ASSERT_TRUE(read);
        auto docId = (startDoc + nReads) % nDocs;
        respChecker(docId, response.msg);
        if (response.msg.more) {
          additionalReads++;
          if (r.rint(0, 100) < 25) {  // 75% of the time, do another read if there are more
            break;
          }
        } else {
          // only increment nReads on final responses
          nReads++;
          break;
        }
      }

    } // end for(;;)
    unused(additionalReads);
  }


  void doThreadSafeSearch(int nThreads, int64_t nQueries, int64_t nDocs, RequestCreator& reqCreator, ResponseChecker& respChecker) {
    // we use threads here instead of tasks because there was an issue with task_group::wait
    // stealing work that somehow led to a deadlock.
    std::vector<std::unique_ptr<std::thread>> threads(nThreads);

    std::atomic_int64_t queries = 0;

    for (int i=0; i<nThreads; i++) {
      threads[i] = std::make_unique<std::thread>(
              [&,i,this]{
                Rng r(rng_seed + i);
                // std::cout << "STARTED TEST THREAD " << i <<  " worker=" << exec.this_worker_id() << std::endl;
                for (;;) {
                  auto sz = r.rint(1, 20);  // number of queries in the streaming search

                  auto qnum = queries.fetch_add(sz, std::memory_order_relaxed);
                  if (qnum >= nQueries) break;
                  doStreamingSearches(r, qnum, sz, nDocs, reqCreator, respChecker);
                }
              }
      );
    }

    // wait for all the threads
    for (int i=0; i<nThreads; i++) {
      threads[i]->join();
    }
  }


};

TEST_F(GrpcIndexTest, maxSegmentsCommitDurablyPublishesMergedLayout) {
  CollectionHelper helper("main");
  helper.getIndexWriter()->setMergeFactor(100);
  for (int i = 0; i < 3; i++) {
    helper.index(flatdoc("id", "grpc-merge-" + std::to_string(i)), UpdateMessage::COMMIT);
  }
  ASSERT_EQ(3u, helper.durableSegmentCount());

  CollectionHelper::UpdateBuilder request;
  request.collection("main").commit(false, 1);
  Reply<luxir::api::UpdateResponse> response;
  grpc::ClientContext context;
  grpc::Status status = hppUnaryCall(channel.get(), rpc::Update, &context,
                                     request.finish(), &response);

  ASSERT_TRUE(status.ok()) << status.error_message();
  EXPECT_EQ(luxir::api::UpdateResponse_::Status::OK, response.msg.status);
  EXPECT_EQ(1u, helper.durableSegmentCount());
}


TEST_F(GrpcIndexTest, getAndDeleteById) {
  auto rows = [&](std::vector<std::string_view> ids) -> int64_t {
    grpc::ClientContext context;
    HppClientReaderWriter<luxir::api::GetRequest, luxir::api::SearchResponse> stream(channel.get(), rpc::Get, &context);
    luxir::api::GetRequest get;
    get.ids = ids;
    EXPECT_TRUE(stream.Write(get));
    EXPECT_TRUE(stream.WritesDone());
    Reply<luxir::api::SearchResponse> reply;
    EXPECT_TRUE(stream.Read(&reply));
    int64_t count = std::get<luxir::api::DocList>(reply.msg.ops.at("docs")->kind).row_count;
    EXPECT_TRUE(stream.Finish().ok());
    return count;
  };
  {
    Reply<luxir::api::UpdateResponse> response;
    grpc::ClientContext context;
    CollectionHelper::UpdateBuilder b;
    b.add(flatdoc("id", "ga")).add(flatdoc("id", "gb")).commit();
    ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response).ok());
  }
  EXPECT_EQ(2, rows({"ga", "gb", "missing"}));

  Reply<luxir::api::UpdateResponse> deleted;
  grpc::ClientContext context;
  luxir::api::DeleteRequest del;
  std::array<std::string_view, 1> ids = {"ga"};
  del.ids = ids;
  del.commit.emplace();
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::Delete, &context, del, &deleted).ok());
  EXPECT_EQ(luxir::api::UpdateResponse_::Status::OK, deleted.msg.status);
  EXPECT_FALSE(deleted.msg.commit.empty());
  EXPECT_EQ(1, rows({"ga", "gb"}));
}

TEST_F(GrpcIndexTest, streamingSearch) {
  TrivialSearchRequest fixture;
  Reply<luxir::api::SearchResponse> result;
  grpc::ClientContext context;  // need a new one for each RPC

  // The grpc write and read interfaces are specified to be thread-safe with respect to each other, which should mean
  // that we can have a separate thread reading responses while the main thread is writing requests.
  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
    channel.get(), rpc::Search, &context);

  constexpr std::array<std::string_view, 3> ids = {"A", "B", "C"};
  for (std::string_view id : ids) {
    fixture.request.request_id = id;
    ASSERT_TRUE(stream.Write(fixture.request));
  }

  bool ok1 = stream.WritesDone();  // can replace with WriteLast? is it more efficient?
  ASSERT_TRUE(ok1);

  std::array<bool, ids.size()> received{};
  while (stream.Read(&result)) {
    EXPECT_FALSE(result.msg.more);
    auto it = std::find(ids.begin(), ids.end(), result.msg.request_id);
    ASSERT_NE(ids.end(), it);
    received[(size_t)(it - ids.begin())] = true;
  }

  EXPECT_TRUE(std::ranges::all_of(received, [](bool value) { return value; }));

  grpc::Status status = stream.Finish();
  GRPC_DEBUG("CLIENT FINISHED");

  ASSERT_TRUE(status.ok());
}


// One stream with many requests and a reader active while the writer sends.
TEST_F(GrpcIndexTest, streamingSearchConcurrentReadWrite) {
  TrivialSearchRequest fixture;
  Reply<luxir::api::SearchResponse> result;
  grpc::ClientContext context;  // need a new one for each RPC

  HppClientReaderWriter<luxir::api::SearchRequest, luxir::api::SearchResponse> stream(
    channel.get(), rpc::Search, &context);

  oneapi::tbb::task_group tasks;

  const int64_t numRequests = 100;
  std::vector<bool> received((size_t)numRequests);

  tasks.run(
          [&] {
            while (stream.Read(&result)) {
              EXPECT_FALSE(result.msg.more);
              int64_t id = -1;
              auto [ptr, ec] = std::from_chars(
                  result.msg.request_id.data(),
                  result.msg.request_id.data() + result.msg.request_id.size(), id);
              ASSERT_EQ(std::errc(), ec);
              ASSERT_EQ(result.msg.request_id.data() + result.msg.request_id.size(), ptr);
              ASSERT_GE(id, 0);
              ASSERT_LT(id, numRequests);
              received[(size_t)id] = true;
            }
          });

  for (int i=0; i<numRequests; i++) {
    std::string id = std::to_string(i);
    fixture.request.request_id = id;
    ASSERT_TRUE(stream.Write(fixture.request));
  }

  bool ok = stream.WritesDone();
  ASSERT_TRUE(ok);

  // Wait to read all responses.  How to do a timeout if one never comes?
  tasks.wait();

  EXPECT_TRUE(std::ranges::all_of(received, [](bool value) { return value; }));

  grpc::Status status = stream.Finish();
  GRPC_DEBUG("CLIENT FINISHED");

  ASSERT_TRUE(status.ok());
}



// Test to see if our generic methods of communication (client objects, grpcserver impl, etc) are thread safe.
// This does not test application logic for thread safety, just the communications infrastructure (and how we use it.)
TEST_F(GrpcIndexTest, threadsafe) {
  int nTasks = 50;
  int callsPerTask = 10;
  std::vector<std::thread> threads;
  threads.reserve(nTasks);

  for (int i=0; i<nTasks; i++) {
    threads.emplace_back(
            [=,this]{
              // std::cout << "STARTED TEST THREAD " << i <<  " worker=" << exec.this_worker_id() << std::endl;

              for (int j=0; j<callsPerTask; j++) {
                grpc::ClientContext context;  // need a new one for each RPC
                if ((i+j)%2 == 0) {
                  std::string id = std::to_string(i) + ":" + std::to_string(j);
                  luxir::api::UpdateRequest request;
                  request.collection = "main";
                  request.request_id = id;
                  Reply<luxir::api::UpdateResponse> result;
                  grpc::Status status = hppUnaryCall(
                      channel.get(), rpc::Update, &context, request, &result);
                  ASSERT_TRUE(status.ok()) << status.error_message();
                  EXPECT_EQ(luxir::api::UpdateResponse_::Status::OK, result.msg.status);
                  EXPECT_EQ(id, result.msg.request_id);
                } else {
                  luxir::api::SchemaRequest request;
                  request.collection = "main";
                  Reply<luxir::api::SchemaResponse> result;
                  grpc::Status status = hppUnaryCall(
                      channel.get(), rpc::GetSchema, &context, request, &result);
                  ASSERT_TRUE(status.ok()) << status.error_message();
                  EXPECT_TRUE(result.msg.schema.has_value());
                }
              }
            });
  }

  for (auto& thread : threads) thread.join();
}

//
// Stress test multi-threaded indexing and searching.
//
TEST_F(GrpcIndexTest, threadsafeIndex) {
  int nThreads = 32;
  int64_t nDocs = 100;  // pump this up for good stress testing.
  int streamingPercent = 50;  // percent of the requests that use streaming
  int commitPercent = 10;
  int waitForMergesPercent = 30;  // of commits, fraction that wait for in-flight merges before publishing
  uint32_t percentFacet = 50; // percent of the requests that use facets

  // clear the index
  luxir::test::CollectionHelper ch("main");

  doThreadSafeIndex(nThreads, nDocs, streamingPercent, commitPercent, waitForMergesPercent);

  RequestCreator requestCreator = [&](int64_t docid, luxir::test::LocalReq& req) {
    req.collection("main").requestId(std::to_string(docid));  // set request id to the id so we know what doc we are looking for
    // try to retrieve the document we just indexed
    auto& q = req.topDocs("q").countLimit().matchQuery("id", std::to_string(docid));
    for (auto& field : retrieveFields) q.fields({std::string(field)});

    // Sometimes add integer facet request for id_i
    if (SplitMix64(docid)() % 100 < percentFacet) {
      q.facet("f", "id_i").limit(10);
    }
  };

  ResponseChecker responseChecker = [&](int64_t docid, const luxir::api::SearchResponse& response) {
    const auto& docList = std::get<luxir::api::DocList>(response.ops.at("q")->kind);
    ASSERT_TRUE(docList.found.has_value());
    ASSERT_EQ(1, *docList.found);  // FIXME!  this comes up as "2" now sometimes with nDocs=100????
    ASSERT_EQ(docList.columns.size(), retrieveFields.size()); // this might change in the future.
    verifyDoc(docid, docList.columns);

    // do same calculation to see if facet was requested
    if (SplitMix64(docid)() % 100 < percentFacet) {
      // verify the facet response.  It should be a single bucket with id_i=docid and count=1
      const auto& facetResult = std::get<luxir::api::FacetResult>(docList.ops.at("f")->kind);
      ASSERT_TRUE(facetResult.bucket_ids.has_value());
      const auto& bucketIds = std::get<luxir::api::ColInt>(facetResult.bucket_ids->kind);
      ASSERT_EQ(1u, bucketIds.v.size());
      ASSERT_EQ(docid, bucketIds.v[0]);
      ASSERT_EQ(1u, facetResult.counts.size());
      ASSERT_EQ(1, facetResult.counts[0]);
    }
  };

  doThreadSafeSearch(nThreads, nDocs, nDocs, requestCreator, responseChecker);

  // Now let's do a test designed to uncover codec thread-safety bugs -
  // unpacking blocks of docids, frequencies, or positions concurrently should do it.

  RequestCreator reqc2 = [&](int64_t docid, luxir::test::LocalReq& req) {
    req.collection("main").requestId(std::to_string(docid));
    // the field t2_w contains integers from 1-10, 1-100, and 1-1000.  So if we search for
    // something like "0" it should match > 11% of the docs and use block compression in the codec
    // provided there are enough docs in the index (otherwise tail compression is used).
    req.topDocs("q").countLimit().limit(1).matchQuery("t2_w", std::to_string(docid % 10));
  };

  // record the number of hits per query in a boost flat unordered map
  boost::unordered::unordered_flat_map<int64_t, int64_t> hits;

  ResponseChecker respc2 = [&](int64_t docid, const luxir::api::SearchResponse& response) {
    const auto& docList = std::get<luxir::api::DocList>(response.ops.at("q")->kind);
    // not too much to check here... just record the hits we got
    ASSERT_TRUE(docList.found.has_value());
    hits[docid % 10] = *docList.found;
  };

  // this pass records the number of hits per t2_w:[0 - 10]
  doThreadSafeSearch(1, 10, nDocs, reqc2, respc2);

  // now we can check the hits to see if we got the expected number of hits for each t2_w:[0 - 10]
  ResponseChecker respc2verify = [&](int64_t docid, const luxir::api::SearchResponse& response) {
    const auto& docList = std::get<luxir::api::DocList>(response.ops.at("q")->kind);
    ASSERT_TRUE(docList.found.has_value());
    ASSERT_EQ(hits[docid % 10], *docList.found);
  };

  // With 10K docs and 32 threads, this reliably failed with the old non-thread-safe
  // SIMDCompressionLib codecs (ASan often caught a double-free). The FastPFOR codecs
  // we use now are thread-safe by construction (stack-resident bit packers); this guards it.
  doThreadSafeSearch(nThreads, nDocs, nDocs, reqc2, respc2verify);

  //
  // Now test streaming back multiple responses per request
  //
  int64_t limit=50;
  int32_t batchSize = 5;
  RequestCreator reqc3 = [&](int64_t docid, luxir::test::LocalReq& req) {
    req.collection("main").requestId(std::to_string(docid));
    auto& q = req.topDocs("q").countLimit().limit(limit).batchSize(batchSize)
                 .matchQuery("t2_w", std::to_string(docid % 10));
    for (auto& field : retrieveFields) q.fields({std::string(field)});
  };

  ResponseChecker respc3 = [&](int64_t docid, const luxir::api::SearchResponse& response) {
    unused(docid);
    const auto& docList = std::get<luxir::api::DocList>(response.ops.at("q")->kind);
    // because responses are streaming and not necessarily in order across different logical requests,
    // we need to get the number used to generate the query from the request id
    std::string requestId = idString(response.request_id);
    long long reqid = 0;
    auto [ptr, ec] = std::from_chars(requestId.data(), requestId.data() + requestId.size(), reqid);
    ASSERT_EQ(std::errc(), ec);
    unused(ptr);

    ASSERT_TRUE(docList.found.has_value());
    ASSERT_EQ(hits[reqid % 10], *docList.found);
    if (*docList.found == 0) return;

    auto max = std::min(limit, (int64_t)*docList.found);
    auto expectedColSize = response.more ? batchSize : max % batchSize;
    if (expectedColSize == 0) expectedColSize = batchSize;
    size_t expectedSize = (size_t)expectedColSize;

    // check the id field
    const auto& idColumn = std::get<luxir::api::ColStr>(docList.columns.at("id").kind);
    if (idColumn.v.size() != expectedSize) {
      LOG_ERROR("CLIENT RESULT: request_id={} more={} found={}", requestId, response.more, *docList.found);
    }
    ASSERT_EQ(expectedSize, idColumn.v.size());

    for (size_t i=0; i<expectedSize; i++) {
      verifyDoc(-1, docList.columns, (int)i);
    }
  };

  doThreadSafeSearch(nThreads, nDocs, nDocs, reqc3, respc3);
}


TEST_F(GrpcIndexTest, addDocs) {

  // Setup request
  CollectionHelper::UpdateBuilder b;
  Reply<luxir::api::UpdateResponse> response;

  b.collection("main");

  b.add(flatdoc("text1_w", std::string("my first field value"),
                "text2_w", std::string("my second field value")));

  b.add(flatdoc("text1_w", std::string("my first field value of 2nd doc"),
                "text1_w", std::string("my second field value of 2nd doc"),
                "text2_w", std::string("third field of 2nd doc")));

  GRPC_DEBUG("CLIENT REQ: docs={}", 2);

  grpc::ClientContext context;
  grpc::Status status = hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response);

  if (!status.ok()) {
    LOG_ERROR("grpc call failed!: code={} msg={}", (int)status.error_code(), status.error_message());
  } else {
    GRPC_DEBUG("I got id:{}", idString(response.msg.request_id));
  }

}

// Geo point objects and strings arrive as Map and string Vals in the binary
// protobuf encoding, the same as over HTTP JSON.
TEST_F(GrpcIndexTest, geoPointFormatsOverProtobuf) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("loc");
  field.type = api::FieldDef::FieldClass::GEO_POINT;
  field.index = api::FieldDef::IndexMode::RANGE;
  field.multi = api::FieldDef::MultiMode::DEFAULT;
  schema.set(helper.collection());

  std::pmr::monotonic_buffer_resource mr;
  api::UpdateRequest request;
  std::string error;
  ASSERT_TRUE(api::read_json(request,
      R"({"docs":[{"id":"obj","loc":{"lat":50.5,"lon":10.5}},)"
      R"({"id":"geojson","loc":{"type":"Point","coordinates":[10.6,50.6]}},)"
      R"j({"id":"strs","loc":["50.7,10.7","POINT (10.8 50.8)","u0zrq"]},)j"
      R"({"id":"far","loc":[-74.0,40.7]}],"commit":{}})", mr, &error)) << error;
  Reply<api::UpdateResponse> response;
  grpc::ClientContext context;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::Update, &context, request, &response).ok());
  EXPECT_EQ(api::UpdateResponse_::Status::OK, response.msg.status);

  auto req = localReq(luxirNode->getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.rawQuery() = qb::geoBox(cur.mr(), "loc", 50.0, 51.0, 10.0, 11.0);
  cur.fields({"id"}).limit(10);
  req->execute();
  ASSERT_OK(req);
  std::vector<std::string> ids;
  for (const auto& doc : req->getDocs()) ids.push_back(std::get<std::string>(*find(doc, "id")));
  std::ranges::sort(ids);
  EXPECT_EQ((std::vector<std::string>{"geojson", "obj", "strs"}), ids);
}

// A writer precondition no plugin holds refuses the update before admission,
// with the plugin's code in the status details (the example plugin checks
// "example:<generation>"; the node holds generation 1).
TEST_F(GrpcIndexTest, writerPreconditionRefusal) {
  auto call = [&](std::string_view precondition, grpc::Status& status) {
    std::pmr::monotonic_buffer_resource mr;
    api::UpdateRequest request;
    std::string error;
    EXPECT_TRUE(api::read_json(request, std::format(R"({{"docs":[{{"id":"grpc-wp"}}],"commit":{{}},"writer_precondition":"{}"}})", precondition), mr, &error)) << error;
    Reply<api::UpdateResponse> response;
    grpc::ClientContext context;
    status = hppUnaryCall(channel.get(), rpc::Update, &context, request, &response);
    return response.msg.status;
  };
  for (auto [precondition, code] : {std::pair{"example:7", "epoch_stale"},
                                    std::pair{"unknown:1", "writer_precondition_unchecked"}}) {
    grpc::Status status;
    call(precondition, status);
    EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, status.error_code()) << precondition;
    std::pmr::monotonic_buffer_resource arena;
    luxir::api::Error detail;
    ASSERT_TRUE(decodeRpcStatusDetails(status.error_details(), detail, arena));
    EXPECT_EQ(code, detail.code);
    if (detail.code == "epoch_stale") {
      ASSERT_NE(nullptr, detail.fields.find("epoch"));
      EXPECT_EQ("1", *detail.fields.find("epoch"));
    }
  }
  grpc::Status status;
  EXPECT_EQ(api::UpdateResponse_::Status::OK, call("example:1", status));
  EXPECT_TRUE(status.ok()) << status.error_message();

  // Replaced between the first check and the capture of the writer.
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  auto reset = scope_guard([state]() {
    state->checksUntilMove.store(0);
    state->writerGeneration.store(1);
  });
  state->checksUntilMove.store(1);
  call("example:1", status);
  EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, status.error_code()) << status.error_message();
}

TEST_F(GrpcIndexTest, unsafeCollectionNameIsInvalidArgument) {
  CollectionHelper::UpdateBuilder b;
  Reply<luxir::api::UpdateResponse> response;
  b.collection("../bad");
  b.add(flatdoc("id", "grpc-bad-name", "title_w", "badname token"));

  grpc::ClientContext context;
  grpc::Status status = hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response);

  EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, status.error_code());
  EXPECT_NE(status.error_message().find("must start with a lowercase letter"), std::string::npos)
      << status.error_message();
  // The status details carry the wire Error with the stable code and kind.
  std::pmr::monotonic_buffer_resource arena;
  luxir::api::Error detail;
  ASSERT_TRUE(decodeRpcStatusDetails(status.error_details(), detail, arena));
  EXPECT_EQ("invalid_collection_name", detail.code);
  EXPECT_EQ(luxir::api::Error::Kind::INVALID_REQUEST, detail.kind);
  EXPECT_EQ(status.error_message(), detail.message);

  // The same name is the request's fault on delete too, not a not-found.
  luxir::api::DeleteCollectionRequest del;
  del.name = "../bad";
  grpc::ClientContext delContext;
  Reply<luxir::api::DeleteCollectionResponse> delReply;
  auto delStatus = hppUnaryCall(channel.get(), rpc::DeleteCollection, &delContext, del, &delReply);
  EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, delStatus.error_code()) << delStatus.error_message();
}

// A request id sent as x-request-id call metadata names the call in the
// server's log lines (and response echoes) when the message carries no
// request_id of its own; a message's request_id wins.
TEST_F(GrpcIndexTest, metadataRequestIdWhenTheMessageHasNone) {
  struct NoRateLimit {  // rejection lines are rate-limited per call site
    int64_t saved = logs::settings().rateLimitMs;
    NoRateLimit() { logs::settings().rateLimitMs = 0; }
    ~NoRateLimit() { logs::settings().rateLimitMs = saved; }
  } noRateLimit;
  // A search's failure line is written once its response is out: poll.
  auto logged = [](const ExpectLog& log) {
    for (int i = 0; i < 500 && log.suppressed() == 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return log.suppressed() > 0;
  };
  auto update = [&](std::string_view collection, std::string_view messageId, const char* metadataId,
                    Reply<api::UpdateResponse>& response) {
    CollectionHelper::UpdateBuilder b;
    b.collection(collection);
    if (!messageId.empty()) b.requestId(messageId);
    b.add(flatdoc("id", "rid-doc"));
    grpc::ClientContext context;
    context.AddMetadata("x-request-id", metadataId);
    return hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response).error_code();
  };

  {
    ExpectLog log("meta-update-1");
    Reply<api::UpdateResponse> response;
    EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, update("../bad", "", "meta-update-1", response));
    EXPECT_TRUE(logged(log));
    EXPECT_EQ(grpc::StatusCode::OK, update("main", "", "meta-update-1", response));
    EXPECT_EQ("meta-update-1", response.msg.request_id);
  }
  {
    ExpectLog log("meta-search-1");
    auto lreq = localReq(luxirNode->getSearchEngine());
    lreq->collection("no_such_collection").topDocs("q").allQuery();
    grpc::ClientContext context;
    context.AddMetadata("x-request-id", "meta-search-1");
    HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
    ASSERT_TRUE(stream.Write(lreq->proto));
    stream.WritesDone();
    Reply<api::SearchResponse> response;
    while (stream.Read(&response)) {}
    (void)stream.Finish();
    EXPECT_TRUE(logged(log));
  }
  {
    // SetSchema has no request_id field: only the metadata names it.
    ExpectLog log("meta-schema-1");
    api::SchemaRequest schema;
    schema.collection = "../bad";
    schema.schema.emplace();
    grpc::ClientContext context;
    context.AddMetadata("x-request-id", "meta-schema-1");
    Reply<api::SchemaResponse> changed;
    EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT,
              hppUnaryCall(channel.get(), rpc::SetSchema, &context, schema, &changed).error_code());
    EXPECT_TRUE(logged(log));
  }
  {
    ExpectLog wins("message-id-1");
    ExpectLog loses("meta-loses-1");
    Reply<api::UpdateResponse> response;
    EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, update("../bad", "message-id-1", "meta-loses-1", response));
    EXPECT_TRUE(logged(wins));
    EXPECT_EQ(grpc::StatusCode::OK, update("main", "message-id-1", "meta-loses-1", response));
    EXPECT_EQ("message-id-1", response.msg.request_id);
    EXPECT_EQ(0u, loses.suppressed());
  }
}

TEST(RequestIdTest, sanitizeKeepsPrintableAsciiAndCapsLength) {
  EXPECT_EQ("abc-123_x.y:z/9", sanitizeRequestId("abc-123_x.y:z/9"));
  EXPECT_EQ("abinjected=1", sanitizeRequestId("a b\n\"injected=1\x01\xc3\xa9'"));
  EXPECT_EQ(kMaxMetadataRequestIdBytes, sanitizeRequestId(std::string(1000, 'r')).size());
  EXPECT_EQ("", sanitizeRequestId("\n\r\t "));
}

// The receive limit defaults to --indexing.max-request-body, well above gRPC's
// own 4 MiB default; a message over it fails with RESOURCE_EXHAUSTED.
TEST_F(GrpcIndexTest, maxReceiveMessageSize) {
  auto update = [&](std::string_view id, size_t textBytes, size_t docs) {
    CollectionHelper::UpdateBuilder b;
    b.collection("grpc_msg_size");
    std::string text(textBytes, 'x');
    for (size_t i = 0; i < docs; i++) {
      b.add(flatdoc("id", std::format("{}{}", id, i), "body_s", text));
    }
    grpc::ClientContext context;
    Reply<luxir::api::UpdateResponse> response;
    return hppUnaryCall(channel.get(), rpc::Update, &context, b.finish(), &response);
  };

  auto ok = update("a", 1024, 6000);  // ~6 MiB
  EXPECT_TRUE(ok.ok()) << ok.error_message();

  size_t limit = (size_t)luxirNode->getConfig().ingest.max_request_body;
  auto big = update("b", limit + 1, 1);
  EXPECT_EQ(grpc::StatusCode::RESOURCE_EXHAUSTED, big.error_code());
  EXPECT_NE(big.error_message().find(std::to_string(limit)), std::string::npos) << big.error_message();
}

TEST_F(GrpcIndexTest, addDocsStream) {
  // Setup request
  Reply<luxir::api::UpdateResponse> response;
  grpc::ClientContext context;  // need a new one for each RPC

  CollectionHelper::UpdateBuilder req;
  req.collection("main");

  req.add(flatdoc("text1_w", std::string("x1"), "text2_w", std::string("x2")));

  GRPC_DEBUG("CLIENT REQ: docs={}", 1);

  HppClientReaderWriter<luxir::api::UpdateRequest, luxir::api::UpdateResponse> stream(
    channel.get(), rpc::UpdateStream, &context);
  bool wrote = stream.Write(req.finish());
  ASSERT_TRUE(wrote);

  CollectionHelper::UpdateBuilder req2;
  req2.collection("main");  // TODO: allow this to not be set if same as last message!

  req2.add(flatdoc("text1_w", std::string("x3"), "text2_w", std::string("x4"), "text3_w", std::string("x5")));

  wrote = stream.Write(req2.finish());
  ASSERT_TRUE(wrote);

  bool ok = stream.WritesDone();  // can replace with WriteLast? is it more efficient?
  ASSERT_TRUE(ok);

  while (stream.Read(&response)) {
    GRPC_DEBUG("CLIENT RESULT: status={}", (int)response.msg.status);
  }

  grpc::Status status = stream.Finish();
  GRPC_DEBUG("STREAMING UPDATE CLIENT FINISHED");
  ASSERT_TRUE(status.ok());
}


TEST_F(GrpcIndexTest, addDocsStream2) {
  doStreamingUpdates(rng, 10,50);
}

TEST_F(GrpcIndexTest, visibility) {
   ASSERT_EQ(0, getDocCount());

  // Write Stream
  grpc::ClientContext wcontext;  // need a new one for each RPC
  HppClientReaderWriter<luxir::api::UpdateRequest, luxir::api::UpdateResponse> wstream(
    channel.get(), rpc::UpdateStream, &wcontext);

  {
    CollectionHelper::UpdateBuilder req;
    Reply<luxir::api::UpdateResponse> response;

    req.collection("main");

    req.add(flatdoc("text1_w", std::string("x1"), "text2_w", std::string("x2")));

    GRPC_DEBUG("CLIENT REQ: docs={}", 1);

    bool wrote = wstream.Write(req.finish());
    ASSERT_TRUE(wrote);

    // wait for the write response
    bool read = wstream.Read(&response);
    ASSERT_TRUE(read);
  }

  ASSERT_EQ(0, getDocCount());

  {
    CollectionHelper::UpdateBuilder req;
    Reply<luxir::api::UpdateResponse> response;

    req.collection("main");
    req.commit();

    req.add(flatdoc("text1_w", std::string("x3"), "text2_w", std::string("x4")));

    GRPC_DEBUG("CLIENT REQ: docs={}", 1);

    bool wrote = wstream.Write(req.finish());
    ASSERT_TRUE(wrote);

    // wait for the write response
    bool read = wstream.Read(&response);
    ASSERT_TRUE(read);
  }

  ASSERT_EQ(2, getDocCount());

  bool ok = wstream.WritesDone();
  ASSERT_TRUE(ok);

  Reply<luxir::api::UpdateResponse> response;
  while (wstream.Read(&response)) {
    GRPC_DEBUG("CLIENT RESULT: status={}", (int)response.msg.status);
  }

  grpc::Status status = wstream.Finish();
  GRPC_DEBUG("STREAMING UPDATE CLIENT FINISHED");
  ASSERT_TRUE(status.ok());
}

TEST_F(GrpcIndexTest, replicaBarrierAndSearchFloor) {
  CollectionHelper helper("main");
  helper.index(flatdoc("id", "floor"), UpdateMessage::COMMIT);
  api::UpdateRequest update;
  update.commit.emplace();
  update.commit->wait_for_replicas = api::ReplicaRequirement{api::AllReplicas{}};
  update.commit->commit_within_ms = 60000;
  Reply<api::UpdateResponse> reply;
  grpc::ClientContext unary;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::Update, &unary, update, &reply).ok());
  ASSERT_TRUE(reply.msg.replicas.has_value());
  EXPECT_EQ(api::ReplicaResult::Outcome::SATISFIED, reply.msg.replicas->outcome);
  ASSERT_FALSE(reply.msg.commit.empty());
  std::string token(reply.msg.commit);

  update.commit->wait_for_replicas = api::ReplicaRequirement{uint32_t{1}};
  update.commit->wait_for_replicas_timeout_ms = 0;
  grpc::ClientContext updates;
  HppClientReaderWriter<api::UpdateRequest, api::UpdateResponse> updateStream(channel.get(), rpc::UpdateStream, &updates);
  ASSERT_TRUE(updateStream.Write(update)); updateStream.WritesDone();
  ASSERT_TRUE(updateStream.Read(&reply));
  ASSERT_TRUE(reply.msg.replicas); EXPECT_EQ(api::ReplicaResult::Outcome::TIMED_OUT, reply.msg.replicas->outcome);
  EXPECT_TRUE(updateStream.Finish().ok());

  TrivialSearchRequest fixture;
  fixture.request.min_commit = token;
  grpc::ClientContext searches;
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &searches);
  ASSERT_TRUE(stream.Write(fixture.request));
  Reply<api::SearchResponse> response;
  ASSERT_TRUE(stream.Read(&response)); EXPECT_FALSE(response.msg.error);
  auto future = helper.collection().getShard()->getSnapshots().snapshot()->id; future.index_gen++;
  token = future.token(); fixture.request.min_commit = token; fixture.request.min_commit_timeout_ms = 5000;
  std::atomic<bool> parked{false};
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* { parked = true; return nullptr; });
  ASSERT_TRUE(stream.Write(fixture.request));
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!parked && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  ASSERT_TRUE(parked);
  helper.index(flatdoc("id", "after-floor"), UpdateMessage::COMMIT);
  ASSERT_TRUE(stream.Read(&response)); EXPECT_FALSE(response.msg.error);
  future.index_gen += 100;
  token = future.token(); fixture.request.min_commit = token; fixture.request.min_commit_timeout_ms = 0;
  ASSERT_TRUE(stream.Write(fixture.request));
  ASSERT_TRUE(stream.Read(&response)); ASSERT_TRUE(response.msg.error);
  EXPECT_EQ("stale_replica", response.msg.error->code);
  token = "other:1"; fixture.request.min_commit = token;
  ASSERT_TRUE(stream.Write(fixture.request)); stream.WritesDone();
  ASSERT_TRUE(stream.Read(&response)); ASSERT_TRUE(response.msg.error);
  EXPECT_EQ("commit_incarnation_mismatch", response.msg.error->code);
  EXPECT_TRUE(stream.Finish().ok());
}

TEST_F(GrpcIndexTest, pipelinedUpdatesEnableReplicaWaitAfterAdmission) {
  // Each stream starts without a wait, then enables cancellation while earlier
  // updates can still complete on indexing threads.
  for (int round = 0; round < 16; round++) {
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(10));
    HppClientReaderWriter<api::UpdateRequest, api::UpdateResponse> stream(channel.get(), rpc::UpdateStream, &context);
    for (int i = 0; i < 8; i++) {
      api::UpdateRequest update;
      update.commit.emplace();
      if (i % 2) {
        update.commit->wait_for_replicas = api::ReplicaRequirement{uint32_t{1}};
        update.commit->wait_for_replicas_timeout_ms = 0;
      }
      ASSERT_TRUE(stream.Write(update));
    }
    stream.WritesDone();
    Reply<api::UpdateResponse> reply;
    int responses = 0, waits = 0;
    while (stream.Read(&reply)) {
      EXPECT_FALSE(reply.msg.error);
      EXPECT_FALSE(reply.msg.commit.empty());
      if (reply.msg.replicas) { waits++; EXPECT_EQ(api::ReplicaResult::Outcome::TIMED_OUT, reply.msg.replicas->outcome); }
      responses++;
    }
    EXPECT_TRUE(stream.Finish().ok());
    EXPECT_EQ(8, responses);
    EXPECT_EQ(4, waits);
  }
}

TEST_F(GrpcIndexTest, invalidSchemaDoesNotCreateCollection) {
  api::SchemaRequest request;
  request.collection = "grpc_schema_validation";
  SchemaBuilder builder;
  auto& field = builder.field("x");
  field.plugin_type.emplace().name = "strng";
  request.schema = builder.def();
  grpc::ClientContext invalid;
  Reply<api::SchemaResponse> reply;
  auto status = hppUnaryCall(channel.get(), rpc::SetSchema, &invalid, request, &reply);
  EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT, status.error_code());
  std::pmr::monotonic_buffer_resource arena;
  api::Error detail;
  ASSERT_TRUE(decodeRpcStatusDetails(status.error_details(), detail, arena));
  EXPECT_EQ("invalid_schema", detail.code);
  EXPECT_THROW(luxirNode->getCollection(request.collection), CollectionNotFoundError);
  EXPECT_TRUE(luxirNode->collections().catalog().incarnations(request.collection).empty());

  field.plugin_type.reset();
  field.type = api::FieldDef::FieldClass::STRING;
  grpc::ClientContext valid;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::SetSchema, &valid, request, &reply).ok());
  auto snapshot = luxirNode->getCollection(request.collection)->getShard()->getSnapshots().snapshot();
  EXPECT_EQ(1u, snapshot->id.index_gen);
  EXPECT_EQ(snapshot->id.token(), reply.msg.commit);
  EXPECT_NE(nullptr, snapshot->schema->getFieldTypePtr("x"));
}

TEST_F(GrpcIndexTest, createAndSchemaWaitForReplicas) {
  api::CreateCollectionRequest create;
  create.name = "grpc_waits";
  create.wait_for_replicas = api::ReplicaRequirement{};
  Reply<api::CreateCollectionResponse> created;
  grpc::ClientContext rejected;
  EXPECT_EQ(grpc::StatusCode::INVALID_ARGUMENT,
            hppUnaryCall(channel.get(), rpc::CreateCollection, &rejected, create, &created).error_code());
  EXPECT_THROW(luxirNode->getCollection("grpc_waits"), CollectionNotFoundError);
  create.wait_for_replicas = api::ReplicaRequirement{uint32_t{1}};
  create.wait_for_replicas_timeout_ms = 0;
  grpc::ClientContext creation;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::CreateCollection, &creation, create, &created).ok());
  EXPECT_FALSE(created.msg.commit.empty());
  EXPECT_EQ(api::ReplicaResult::Outcome::TIMED_OUT, created.msg.replicas->outcome);
  api::SchemaRequest schema;
  schema.collection = create.name;
  schema.schema.emplace();
  schema.wait_for_replicas = api::ReplicaRequirement{api::AllReplicas{}};
  Reply<api::SchemaResponse> changed;
  grpc::ClientContext update;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::SetSchema, &update, schema, &changed).ok());
  EXPECT_GT(CommitId::parse(changed.msg.commit).index_gen, CommitId::parse(created.msg.commit).index_gen);
  EXPECT_EQ(api::ReplicaResult::Outcome::SATISFIED, changed.msg.replicas->outcome);
}

TEST_F(GrpcIndexTest, schemaWritesCompareAndReturnGeneration) {
  api::SchemaRequest schema;
  schema.collection = "main";
  Reply<api::SchemaResponse> before;
  grpc::ClientContext getBefore;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::GetSchema, &getBefore, schema, &before).ok());
  ASSERT_TRUE(before.msg.generation);
  schema.expected_generation = before.msg.generation;
  SchemaBuilder builder;
  builder.field("schema_test_generation_s").type = api::FieldDef::FieldClass::STRING;
  schema.schema = builder.def();
  Reply<api::SchemaResponse> changed, current, stale;
  grpc::ClientContext update;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::SetSchema, &update, schema, &changed).ok());
  ASSERT_TRUE(changed.msg.generation);
  EXPECT_GT(*changed.msg.generation, *before.msg.generation);
  grpc::ClientContext conflict;
  auto status = hppUnaryCall(channel.get(), rpc::SetSchema, &conflict, schema, &stale);
  EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, status.error_code());
  std::pmr::monotonic_buffer_resource arena;
  api::Error detail;
  ASSERT_TRUE(decodeRpcStatusDetails(status.error_details(), detail, arena));
  EXPECT_EQ("schema_generation_conflict", detail.code);
  grpc::ClientContext getAfter;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::GetSchema, &getAfter, schema, &current).ok());
  EXPECT_EQ(changed.msg.generation, current.msg.generation);
}

TEST_F(GrpcIndexTest, updateBodyReleasedBeforeWaitAndClientCancellationDrains) {
  std::atomic<int> destroyed{0};
  Signal::listen("grpcUpdateBodyDestroyed", [&](void*, void*, void*) -> void* { destroyed++; return nullptr; });
  std::promise<void> parked;
  std::promise<api::ReplicaResult> completed;
  Signal::listen("replicaWaitCompleted", [&](void* value, void*, void*) -> void* {
    completed.set_value(*(api::ReplicaResult*)value); return nullptr;
  });
  Signal::listen("replicationWaitParked", [&](void*, void*, void*) -> void* {
    EXPECT_GT(destroyed.load(), 0); parked.set_value(); return nullptr;
  });
  api::UpdateRequest update;
  update.commit.emplace().wait_for_replicas = api::ReplicaRequirement{uint32_t{1}};
  update.commit->wait_for_replicas_timeout_ms = 600000;
  grpc::ClientContext context;
  auto call = std::async(std::launch::async, [&] {
    Reply<api::UpdateResponse> response;
    return hppUnaryCall(channel.get(), rpc::Update, &context, update, &response);
  });
  ASSERT_EQ(std::future_status::ready, parked.get_future().wait_for(std::chrono::seconds(3)));
  context.TryCancel();
  EXPECT_EQ(grpc::StatusCode::CANCELLED, call.get().error_code());
  auto outcome = completed.get_future();
  ASSERT_EQ(std::future_status::ready, outcome.wait_for(std::chrono::seconds(3)));
  EXPECT_EQ(api::ReplicaResult::Outcome::CANCELLED, outcome.get().outcome);
}

TEST_F(GrpcIndexTest, createSchemaAndSearchReturnExactTokens) {
  api::CreateCollectionRequest create;
  create.name = "grpc_tokens";
  Reply<api::CreateCollectionResponse> created;
  grpc::ClientContext creation;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::CreateCollection, &creation, create, &created).ok());
  auto initial = CommitId::parse(created.msg.commit);
  api::SchemaRequest schema;
  schema.collection = create.name;
  schema.schema.emplace();
  Reply<api::SchemaResponse> changed;
  grpc::ClientContext update;
  ASSERT_TRUE(hppUnaryCall(channel.get(), rpc::SetSchema, &update, schema, &changed).ok());
  auto publication = CommitId::parse(changed.msg.commit);
  EXPECT_EQ(initial.incarnation, publication.incarnation);
  EXPECT_GT(publication.index_gen, initial.index_gen);
  api::SearchRequest search;
  search.collection = create.name;
  grpc::ClientContext context;
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  ASSERT_TRUE(stream.Write(search)); stream.WritesDone();
  Reply<api::SearchResponse> result;
  ASSERT_TRUE(stream.Read(&result));
  EXPECT_EQ(publication.token(), result.msg.commit);
  EXPECT_TRUE(stream.Finish().ok());
}

TEST_F(GrpcIndexTest, namedSearchSettingsThroughSchemaAndSearch) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaRequest schema;
  schema.collection = "main";
  ASSERT_TRUE(api::read_json(schema.schema.emplace(),
      R"({"search_settings":{"shop":{"query":"id:a","fields":["id"],"get_scores":true}}})", arena));
  Reply<api::SchemaResponse> changed;
  grpc::ClientContext update;
  auto status = hppUnaryCall(channel.get(), rpc::SetSchema, &update, schema, &changed);
  ASSERT_TRUE(status.ok()) << status.error_message();

  api::SearchRequest search;
  ASSERT_TRUE(api::read_json(search, R"({"collection":"main","settings":"shop","get_scores":false})", arena));
  grpc::ClientContext context;
  HppClientReaderWriter<api::SearchRequest, api::SearchResponse> stream(channel.get(), rpc::Search, &context);
  ASSERT_TRUE(stream.Write(search));
  stream.WritesDone();
  Reply<api::SearchResponse> result;
  ASSERT_TRUE(stream.Read(&result));
  ASSERT_FALSE(result.msg.error);
  const auto& list = *result.msg.ops.at("q")->docList();
  auto ids = std::get<api::ColStr>(list.columns.at("id").kind).v;
  ASSERT_EQ(1u, ids.size());
  EXPECT_EQ("a", ids.front());
  EXPECT_FALSE(list.columns.contains("_score_"));
  EXPECT_TRUE(stream.Finish().ok());
}
