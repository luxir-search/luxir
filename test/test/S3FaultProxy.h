// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir::test {

class S3FaultProxy {
public:
  enum Fault {
    UNAVAILABLE, THROTTLED, TIMED_OUT, REDIRECT, CLOSE_BEFORE_REPLY, CLOSE_BEFORE_BODY, CLOSE_IN_BODY,
    RANGE_INTERVAL, RANGE_TOTAL, DELAY, RESPONSE, CLOSE_IN_REQUEST_BODY, LOSE_REPLY, RESPOND_AFTER_APPLY,
    DELAY_REPLY, CLOSE_AND_DELAY, DELAY_AND_DROP, OMIT_CHECKSUM, COMPOSITE_CHECKSUM, WRONG_CHECKSUM, WRONG_LENGTH
  };
  struct Match {
    std::string method = "";
    std::string path = ""; // Exact encoded path, including the bucket.
    std::optional<bool> uploads = {};
    std::optional<std::string> uploadId = {}; // Encoded. Empty string matches no uploadId.
    std::optional<uint32_t> partNumber = {}; // Zero matches no part number.
    size_t attempt = 0; // One-based per method and target. Zero matches any attempt.
    std::optional<uint64_t> offset = {}; // Match a Range header by its start.
    std::optional<bool> ranged = {}; // Match by the presence of a Range header.
    std::optional<bool> proof = {}; // Match a HEAD by whether it asks for the object's checksum.
    std::optional<bool> abort = {}; // Match a DELETE by whether it names an upload.
  };
  struct Request {
    std::string method;
    std::string path;
    std::string uploadId;
    std::string signer = ""; // The label given to the access key that signed the request. Empty for any other key.
    bool tokenMatches = false; // The request carried the registered synthetic session token.
    bool uploads = false;
    uint32_t partNumber = 0;
    size_t attempt = 0;
    size_t length = 0; // Declared request body length.
    uint64_t bodyCrc = 0; // CRC64NVME over bytes read from the client.
    unsigned upstreamStatus = 0;
    std::string upstreamCode = ""; // The S3 error code from the upstream response, when present.
    unsigned injectedStatus = 0; // A response sent by the proxy without contacting the origin.
    std::string initiatedId = "";
    bool lostReply = false; // The origin answered and the proxy dropped the reply.
    bool checksumHead = false;
    struct Range { uint64_t offset; uint64_t length; };
    std::optional<Range> range = {}; // The requested closed byte interval, if present.
  };
  using Headers = std::vector<std::pair<std::string, std::string>>; // Added to a reply the proxy writes itself.
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
public:
  explicit S3FaultProxy(std::string_view upstream = {});
  ~S3FaultProxy();
  std::string endpoint() const;
  void next(Fault fault, size_t count = 1, std::chrono::milliseconds delay = std::chrono::milliseconds(0));
  // A delayed rule with a status answers locally after release.
  void next(Match match, Fault fault, unsigned status = 0, std::string body = {}, Headers headers = {});
  // Match the basename of a PUT, leaving other traffic alone.
  void nextPut(std::string_view prefix, Fault fault, unsigned status = 0);
  void nextDelete(std::string_view prefix, Fault fault);
  // Rules that no request has matched yet.
  size_t pending() const;
  std::vector<std::string> putKeys() const;
  std::vector<unsigned> faultReplies() const;
  std::vector<Request> trace() const;
  // Requests signed with `accessKey` are traced under `label` from now on. With a nonempty synthetic
  // `expectedToken`, the trace also records whether it matched. Neither credential appears in the trace.
  void labelSigner(std::string accessKey, std::string label, std::string expectedToken = {});
  // Total requests that reached a delay, before forwarding or replying.
  size_t pausedRequests() const;
  size_t faultedPuts() const;
  void respond(unsigned status, std::string body, std::string region = {}, bool truncated = false, Headers headers = {});
  void respondAfterApply(unsigned status, std::string body);
  void releaseDelayed(size_t count = SIZE_MAX);
  void dropConnections(size_t count);
  struct Counts {
    size_t puts = 0;
    size_t gets = 0;
    size_t heads = 0;
    size_t lists = 0;
    size_t posts = 0;
    size_t proofHeads = 0;
    size_t aborts = 0;
    size_t removes = 0;
  };
  Counts counts() const;
  size_t requests() const;
  size_t connections() const;
  size_t inFlight() const;
};

} // namespace luxir::test
