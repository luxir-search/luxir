// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"
#include "S3Credentials.h"
#include <chrono>

namespace luxir {

struct S3Options {
  std::string endpoint;  // Empty selects the regional AWS HTTPS endpoint.
  std::string region = "us-east-1";
  std::string bucket;
  bool pathStyle = false;
  std::string caFile;  // PEM bundle that replaces the system trust store. Loaded when a store opens.
  S3CredentialSource credentials = S3CredentialSource::ENV;  // Read from the environment when a store opens.
  uint32_t activeTransfers = 64;
  uint32_t uploadTransfers = 8;  // Additional slots reserved for upload traffic.
  uint32_t maxAttempts = 5;
  std::chrono::milliseconds timeout = std::chrono::seconds(60); // Includes queues and retries.
  std::chrono::milliseconds uploadTimeout = std::chrono::minutes(15); // Multipart completion can take minutes.
  std::chrono::seconds stallTimeout = std::chrono::seconds(5);
  std::chrono::milliseconds connectTimeout = std::chrono::seconds(2);
  std::chrono::milliseconds retryBase = std::chrono::milliseconds(50);
  // Ceiling of the first delay after a throttling reply. It doubles up to twenty times this, with full jitter.
  std::chrono::milliseconds throttleBase = std::chrono::milliseconds(500);
};

inline constexpr size_t s3CaFileMaxBytes = 1 << 20;  // Curl copies the bundle for each connection.
inline constexpr size_t s3MaxKeyBytes = 1024;        // AWS counts the UTF-8 bytes of the complete key, prefix included.

// Throws a CONFIGURATION error unless a store can open with these options now. Reads the CA file,
// which a store reads again when it opens, and the environment of a credential source that renews itself,
// without asking the source for credentials.
void validateS3Options(const S3Options& options);
class ParamReader;
S3Options readS3Options(const ParamReader& params);

namespace test { class S3TestAccess; }

class S3ObjectStore final : public ObjectStore {
public:
  struct Stats {
    uint64_t requests;  // Logical operations submitted, including rejected requests.
    uint64_t attempts;  // Transfer starts, including failed connects. Curl's internal stale-connection replay stays in one attempt.
    uint64_t retries;   // Extra attempts actually started.
    uint64_t backoffs;  // Delays scheduled, including ones cancelled before the next attempt.
    uint64_t ambiguousBegins; // Multipart Begin attempts that failed after the server may have opened an upload.
    uint64_t throttles; // Throttling replies. Their retries wait longer and spend no attempt of maxAttempts.
    uint64_t credentialFetches;   // Fetch rounds of a credential source that renews itself, the one at open included.
    uint64_t credentialFailures;  // Rounds whose fetch failed or whose reply was refused.
    uint64_t credentialUnchanged; // Rounds that repeated the credentials and expiry already in use.
    uint64_t credentialWaiters;   // Requests waiting now for a round to end, with no usable credentials to sign with.
    std::optional<uint64_t> credentialSeconds; // Until the credentials in use stop being handed out. Empty for fixed keys.
    uint64_t credentialRejections; // Credentials withdrawn before their stated expiry because S3 called their token expired.
    uint64_t authReplays;          // Requests that went back for other credentials after S3 rejected the token of an attempt.
    uint64_t requestErrors;        // Requests completed with an exception, including cancellation.
    uint64_t unknownWrites;        // Conditional writes returned UNKNOWN before any caller proof.
  };
private:
  enum class Operation { GET, HEAD, CHECKSUM, LIST, PUT, BEGIN, PART, COMPLETE, ABORT, REMOVE };
  struct Control {
    Operation op;
    std::string_view key;
    uint64_t limit = 0;
    std::string_view query = {};
    std::span<const std::byte> data = {};
    std::optional<Condition> condition = {};
    std::optional<Checksum> checksum = {};
    std::stop_token stop = {};
    Condition::Admission lane = Condition::CONTROL; // Used when there is no conditional-write admission.
  };
  struct State;
  struct Reply {
    std::string bytes;
    std::string version;
    uint64_t size = 0;
    std::optional<uint64_t> checksum = {};
    Outcome outcome = Outcome::APPLIED;
    std::optional<Failure> firstAmbiguous = {};
    std::optional<Failure> lastFailure = {};
  };
  std::shared_ptr<State> state;

  friend class test::S3TestAccess;
  std::optional<Reply> control(Control control);
  Page listPage(std::string_view prefix, char delimiter, std::optional<std::string_view> token, uint32_t maxKeys, std::stop_token stop = {}, Condition::Admission lane = Condition::CONTROL);

public:
  // Opens the credential source that the options select, from this process's environment. A source that
  // renews itself is asked for its first credentials here, which `stop` can end early.
  explicit S3ObjectStore(S3Options options, std::stop_token stop = {});
  // Opens with a provider in hand. One that renews its credentials serves this store alone, which stops it,
  // and the endpoint has to meet what such credentials ask of it, whatever source the options name.
  S3ObjectStore(S3Options options, std::shared_ptr<S3CredentialProvider> credentials);
  ~S3ObjectStore() override;
  S3ObjectStore(const S3ObjectStore&) = delete;
  S3ObjectStore& operator=(const S3ObjectStore&) = delete;

  std::string nameSpace() const;
  Stats stats() const;
  void shutdown() noexcept override;

  std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop = {}) override;
  std::optional<Probe> probe(std::string_view key, std::stop_token stop = {}) override;
  Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop = {}, Condition::Admission lane = Condition::CONTROL) override;
  bool supportsWrites() const noexcept override { return true; }
  Mutation put(std::string_view key, std::span<const std::byte> bytes, Condition condition, std::stop_token stop = {}) override;
  Upload beginUpload(std::string_view key, std::stop_token stop = {},
                     Condition::Admission lane = Condition::BULK) override;
  Part putPart(const Upload& upload, uint32_t number, std::span<const std::byte> bytes, std::stop_token stop = {}) override;
  Mutation completeUpload(const Upload& upload, std::span<const Part> parts, Checksum checksum,
                          std::stop_token stop = {}) override;
  void abortUpload(const Upload& upload, std::stop_token stop = {}) override;
  std::expected<Checksum, ChecksumMiss> checksum(std::string_view key, std::stop_token stop = {}) override;
  void remove(std::string_view key, std::stop_token stop = {}) override;
  ReadSource::Shape rangeShape() const override;
  // A completion must not wait for another read.
  void getRange(Range range, std::unique_ptr<Completion> done) noexcept override;
  void promoteRange(const ReadOp& op) noexcept override;
};

} // namespace luxir
