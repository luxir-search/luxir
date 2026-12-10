// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
// The update gate (Collections::setUpdateGate): a refusal reaches every
// transport with its code and fields, and refuses each update whole.
#include <atomic>
#include <memory_resource>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include "luxir/server/HttpServer.h"
#include "luxir/server/RpcStatus.h"
#include "test/CollectionHelper.h"
#include "test/GrpcClient.h"
#include "test/GrpcLuxirTest.h"
#include "test/HttpReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// What a plugin that coordinates writer ownership would throw.
ApiError notWriter() {
  return ApiError(ErrorKind::FAILED_PRECONDITION, "not_writer", "another node writes this collection",
                  {{"successor", "node-2"}, {"epoch", "7"}});
}

int64_t liveDocs(std::string_view name) {
  CollectionHelper c(name);
  c.getIndexWriter()->commit();
  return c.collection().getReaderManager().getReader()->liveDocs();
}

}  // namespace

class UpdateGateTest : public GrpcLuxirTest {
protected:
  void TearDown() override {
    luxirNode->collections().setUpdateGate(nullptr);
    GrpcLuxirTest::TearDown();
  }
  void gate(std::string name) {
    luxirNode->collections().setUpdateGate([name](const CollectionId& id) {
      if (id.name == name) throw notWriter();
    });
  }
};

TEST_F(UpdateGateTest, refusesEveryTransportWithItsCodeAndFields) {
  CollectionHelper c("gate_transports");
  ASSERT_TRUE(c.index(flatdoc("id", "before"), UpdateMessage::COMMIT).success);
  gate("gate_transports");

  HttpServer server(*luxirNode, 2, 0);
  server.start();
  auto buffered = httpRequest(server.getPort(), http::verb::post, "/collections/gate_transports/_update?commit=true",
                              R"({"docs":[{"id":"buffered"}]})");
  EXPECT_EQ(409, buffered.result_int()) << buffered.body();
  EXPECT_NE(std::string::npos, buffered.body().find(R"("code":"not_writer")")) << buffered.body();
  EXPECT_NE(std::string::npos, buffered.body().find(R"("fields":{"successor":"node-2","epoch":"7"})"))
      << buffered.body();

  auto streamed = httpRequest(server.getPort(), http::verb::post, "/collections/gate_transports/_update?commit=true",
                              "{\"id\":\"s1\"}\n{\"id\":\"s2\"}\n", "application/x-ndjson");
  EXPECT_EQ(409, streamed.result_int()) << streamed.body();
  EXPECT_NE(std::string::npos, streamed.body().find(R"("fields":{"successor":"node-2","epoch":"7"})"))
      << streamed.body();
  // Another collection is not gated.
  auto open = httpRequest(server.getPort(), http::verb::post, "/collections/gate_open/_update?commit=true",
                          R"({"docs":[{"id":"open"}]})");
  EXPECT_EQ(200, open.result_int()) << open.body();
  server.shutdown();

  CollectionHelper::UpdateBuilder b;
  b.collection("gate_transports");
  b.add(flatdoc("id", "grpc"));
  b.commit();
  Reply<api::UpdateResponse> response;
  grpc::ClientContext context;
  auto status = hppUnaryCall(getChannel().get(), rpc::Update, &context, b.finish(), &response);
  EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, status.error_code());
  std::pmr::monotonic_buffer_resource arena;
  api::Error detail;
  ASSERT_TRUE(decodeRpcStatusDetails(status.error_details(), detail, arena));
  EXPECT_EQ("not_writer", detail.code);
  ASSERT_NE(nullptr, detail.fields.find("successor"));
  EXPECT_EQ("node-2", *detail.fields.find("successor"));
  EXPECT_EQ("7", *detail.fields.find("epoch"));

  // A request that reaches the writer without the transports' check (or
  // after the gate closed) is refused at admission, its fields in-band.
  auto admitted = c.index(flatdoc("id", "direct"), UpdateMessage::COMMIT);
  EXPECT_FALSE(admitted.success);
  EXPECT_EQ("not_writer", admitted.error_code);

  luxirNode->collections().setUpdateGate(nullptr);
  EXPECT_EQ(1, liveDocs("gate_transports"));  // nothing of a refused update was indexed
}

// A schema change is an update: the gate refuses it on every transport,
// before a collection is created for it, and at the writer, which also
// refuses it once admission stopped. Nothing of a refused change is published.
TEST_F(UpdateGateTest, refusesSchemaChanges) {
  CollectionHelper c("gate_schema");
  ASSERT_TRUE(c.index(flatdoc("id", "before"), UpdateMessage::COMMIT).success);
  auto published = [&] { return c.collection().getShard()->getSnapshots().snapshot()->id.token(); };
  auto start = published();
  luxirNode->collections().setUpdateGate([](const CollectionId& id) {
    if (id.name.starts_with("gate_schema")) throw notWriter();
  });

  HttpServer server(*luxirNode, 2, 0);
  server.start();
  constexpr std::string_view change = R"({"fields":{"gated":{"type":"int"}}})";
  auto refused = httpRequest(server.getPort(), http::verb::post, "/collections/gate_schema/_schema", std::string(change));
  EXPECT_EQ(409, refused.result_int()) << refused.body();
  EXPECT_NE(std::string::npos, refused.body().find("not_writer")) << refused.body();
  auto created = httpRequest(server.getPort(), http::verb::post, "/collections/gate_schema_new/_schema", std::string(change));
  EXPECT_EQ(409, created.result_int()) << created.body();
  EXPECT_THROW(luxirNode->getCollection("gate_schema_new"), CollectionNotFoundError);

  api::SchemaRequest request;
  request.collection = "gate_schema";
  request.schema.emplace();
  Reply<api::SchemaResponse> response;
  grpc::ClientContext context;
  auto status = hppUnaryCall(getChannel().get(), rpc::SetSchema, &context, request, &response);
  EXPECT_EQ(grpc::StatusCode::FAILED_PRECONDITION, status.error_code());

  // At the writer, under its publication mutex: the gate, then stopAdmission.
  api::SchemaDef def;
  try {
    c.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
    ADD_FAILURE() << "a schema change was published through a closed gate";
  } catch (const ApiError& e) {
    EXPECT_EQ("not_writer", e.code);
  }
  luxirNode->collections().setUpdateGate(nullptr);
  c.getIndexWriter()->stopAdmission();
  EXPECT_THROW(c.collection().updateSchema(def, api::SchemaRequest_::Mode::SET), ReadOnlyError);
  c.getIndexWriter()->resumeAdmission();
  EXPECT_EQ(start, published()) << "a refused schema change was published";
  EXPECT_EQ(nullptr, c.collection().getSchema()->getFieldTypePtr("gated"));

  auto applied = httpRequest(server.getPort(), http::verb::post, "/collections/gate_schema/_schema", std::string(change));
  EXPECT_EQ(200, applied.result_int()) << applied.body();
  EXPECT_NE(nullptr, c.collection().getSchema()->getFieldTypePtr("gated"));
  server.shutdown();
}

TEST_F(UpdateGateTest, inBandErrorsCarryTheFields) {
  ErrorInfo info{ErrorKind::FAILED_PRECONDITION, "not_writer", "refused", {{"successor", "n2"}}};
  std::pmr::monotonic_buffer_resource arena;
  auto wire = api::build::arenaError(arena, info);
  auto back = api::build::errorInfo(wire);
  EXPECT_EQ(info.fields, back.fields);
  api::UpdateResponse response;
  response.status = api::UpdateResponse_::Status::ERROR;
  response.error = wire;
  std::string json;
  ASSERT_TRUE(api::write_json(response, json));
  EXPECT_NE(std::string::npos, json.find(R"("fields":{"successor":"n2"})")) << json;
}

// A gate that closes while updates run: each is applied whole or refused
// whole, so the documents indexed are exactly those of acknowledged updates.
TEST_F(UpdateGateTest, closingWhileUpdatesRunRefusesEachWhole) {
  constexpr int iterations = 20, threads = 4, batches = 25, batchDocs = 8;
  for (int iteration = 0; iteration < iterations; iteration++) {
    std::string name = "gate_closing_" + std::to_string(iteration);
    CollectionHelper c(name);
    std::atomic<bool> closed{false};
    luxirNode->collections().setUpdateGate([&closed, name](const CollectionId& id) {
      if (id.name == name && closed.load()) throw notWriter();
    });
    std::atomic<int64_t> acknowledged{0};
    std::vector<std::thread> writers;
    for (int t = 0; t < threads; t++) {
      writers.emplace_back([&, t] {
        for (int batch = 0; batch < batches; batch++) {
          std::vector<Doc> docs;
          for (int d = 0; d < batchDocs; d++) {
            docs.push_back(flatdoc("id", std::to_string(t) + "_" + std::to_string(batch) + "_" + std::to_string(d)));
          }
          auto result = c.indexAll(docs);
          if (result.success) {
            acknowledged += batchDocs;
          } else {
            EXPECT_EQ("not_writer", result.error_code) << result.error_message;
          }
        }
      });
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200 * (iteration % 5)));
    closed = true;
    for (auto& writer : writers) writer.join();
    EXPECT_EQ(acknowledged.load(), liveDocs(name)) << "iteration " << iteration;
  }
}
