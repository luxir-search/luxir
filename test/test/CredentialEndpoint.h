// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace luxir { struct TlsConfig; }

namespace luxir::test {

// A loopback HTTP or HTTPS endpoint that answers credential requests from a script.
class CredentialEndpoint {
public:
  struct Reply {
    unsigned status = 200;
    std::string body = "";
    bool held = false;           // Sent only after release().
    std::string location = "";   // A Location header, for a redirect.
    bool disconnect = false;     // Close the connection without sending a reply.
  };
  struct Request {
    std::string target;                        // Path and query as sent.
    std::optional<std::string> authorization;  // The header's value, byte for byte.
    bool sessionToken = false;                // Whether x-amz-security-token was sent.
    std::string method;
    size_t bodyLength = 0;
    std::optional<std::string> contentLength; // The header, including an explicit zero.
    std::optional<std::string> tokenTtl;      // IMDSv2 token request header.
    std::optional<std::string> metadataToken; // IMDSv2 metadata request header.
    bool forwardedFor = false;               // Whether X-Forwarded-For was sent.
    std::string body;
    std::optional<std::string> contentType;
    bool expect = false;                     // Whether Expect was sent.
  };
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
public:
  CredentialEndpoint();
  explicit CredentialEndpoint(const TlsConfig& tls);
  ~CredentialEndpoint();
  std::string origin() const;  // The loopback origin with its assigned port.
  // The JSON body of a container credentials reply.
  static std::string credentials(std::string_view access, std::string_view secret, std::string_view token,
                                 std::chrono::system_clock::time_point expiry);
  void next(Reply reply);    // Answers one request, in the order added.
  void always(Reply reply);  // Answers every request that finds no next() reply.
  void release();            // Sends the replies held so far.
  size_t held() const;       // Requests whose reply is waiting for release().
  std::vector<Request> requests() const;
};

} // namespace luxir::test
