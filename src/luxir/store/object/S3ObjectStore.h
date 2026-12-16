// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"
#include <chrono>

namespace luxir {

struct S3Credentials {
  std::string accessKey;
  std::string secretKey;
  std::string sessionToken;
};

class S3CredentialProvider {
public:
  virtual ~S3CredentialProvider() = default;
  // Returns a local snapshot. The reactor may call this before each attempt.
  virtual S3Credentials credentials() const = 0;
  static std::shared_ptr<const S3CredentialProvider> environment();
};

struct S3Options {
  std::string endpoint;  // Empty selects the regional AWS HTTPS endpoint.
  std::string region = "us-east-1";
  std::string bucket;
  bool pathStyle = false;
  uint32_t activeTransfers = 64;
  uint32_t maxAttempts = 5;
  std::chrono::milliseconds timeout = std::chrono::seconds(60); // Includes queues and retries.
  std::chrono::seconds stallTimeout = std::chrono::seconds(5);
  std::chrono::milliseconds connectTimeout = std::chrono::seconds(2);
  std::chrono::milliseconds retryBase = std::chrono::milliseconds(50);
};

namespace test { class S3TestAccess; }

class S3ObjectStore final : public ObjectStore {
public:
  struct Stats {
    uint64_t requests;  // Logical operations submitted, including rejected requests.
    uint64_t attempts;  // Transfer starts, including failed connects. Curl's internal stale-connection replay stays in one attempt.
    uint64_t retries;   // Extra attempts actually started.
    uint64_t backoffs;  // Delays scheduled, including ones cancelled before the next attempt.
  };
private:
  struct State;
  struct Reply {
    std::string bytes;
    std::string version;
    uint64_t size = 0;
  };
  std::shared_ptr<State> state;

  // Test fixtures use the same signed transport for setup and cleanup.
  friend class test::S3TestAccess;
  std::optional<Reply> control(std::string_view method, std::string_view key, uint64_t maxBytes,
                               std::string_view query = {}, std::string_view body = {}, bool object = true);
  Page listPage(std::string_view prefix, char delimiter, std::optional<std::string_view> token, uint32_t maxKeys);

public:
  explicit S3ObjectStore(S3Options options,
                         std::shared_ptr<const S3CredentialProvider> credentials = S3CredentialProvider::environment());
  ~S3ObjectStore() override;
  S3ObjectStore(const S3ObjectStore&) = delete;
  S3ObjectStore& operator=(const S3ObjectStore&) = delete;

  std::string nameSpace() const;
  Stats stats() const;
  void shutdown() noexcept;

  std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes) override;
  std::optional<Probe> probe(std::string_view key) override;
  Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token) override;
  ReadSource::Shape rangeShape() const override;
  // A completion must not wait for another read.
  void getRange(Range range, std::unique_ptr<Completion> done) noexcept override;
};

} // namespace luxir
