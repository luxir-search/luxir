// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <string>

namespace luxir {

struct S3Credentials {
  using Expiry = std::chrono::sys_time<std::chrono::milliseconds>;
  std::string accessKey;
  std::string secretKey;
  std::string sessionToken;
  std::optional<Expiry> expiry = {};  // As the source stated it. Fixed keys have none.
  // Whose credentials the source says these are: a role name or ARN and an account id. A source that
  // renews credentials must keep naming the same ones. Never logged.
  std::string role = "";
  std::string account = "";
};

// Throws a CONFIGURATION error for a missing key or a byte that cannot go into a request header.
void checkS3Credentials(const S3Credentials& credentials);

// What a store signs with until the next publication. Never changed once published.
struct S3CredentialSnapshot {
  S3Credentials credentials;
  // The provider hands this out until here: the expiry less a safety margin, on its steady clock.
  std::chrono::steady_clock::time_point cutoff = std::chrono::steady_clock::time_point::max();
  uint64_t generation = 0;  // Advances only when the keys or the token change, not for a later expiry alone.
};

// How one fetch round of a renewable source ended, for the requests that joined it while they had nothing to
// sign with. The refresh worker fills it once. Later rounds do not change it.
struct S3CredentialRound {
  std::optional<ObjectStoreError::Kind> failure = {};  // Empty when the round left credentials to use.
  std::atomic<bool> ended = false;  // Stored last, with release: whoever reads true with acquire may read `failure`.
};

// Where a store gets its credentials. Exactly the selected source is read: there is no chain and no fallback.
enum class S3CredentialSource { ENV, CONTAINER, IMDS, WEB_IDENTITY };

class S3CredentialProvider {
public:
  using Snapshot = std::shared_ptr<const S3CredentialSnapshot>;
  // Counters of a source that renews itself, for stats. No request decides anything by them.
  struct Refresh {
    uint64_t rounds = 0;     // Fetch rounds completed, the one at open included.
    uint64_t failures = 0;   // Rounds whose fetch failed or whose reply was refused.
    uint64_t unchanged = 0;  // Rounds that repeated the published credentials and expiry, or ones that S3 rejected.
    uint64_t rejections = 0; // Published credentials withdrawn because S3 said that their token had expired.
    std::optional<std::chrono::seconds> remaining = {};  // Until the published credentials stop being handed out.
  };

  virtual ~S3CredentialProvider() = default;
  // The snapshot to sign with now, read locally and without blocking: the reactor asks before each attempt.
  // Null while a renewable source has nothing usable. A request then waits for the next round to end.
  virtual Snapshot credentials() const = 0;

  // The rest is for a source that renews itself, which serves one store. Fixed credentials keep the defaults.
  // True for credentials that carry a session token and change while the store runs.
  virtual bool renews() const { return false; }
  // The round that is fetching or backing off now, which is the next to end. A request without credentials
  // joins it. It is replaced together with the credentials: the round of credentials that were handed out and
  // then rejected ends with a fetch that started after them. One that has ended already will not be followed
  // by another: the source has given up.
  virtual std::shared_ptr<const S3CredentialRound> round() const { return nullptr; }
  virtual Refresh refresh() const { return {}; }
  // S3 answered a request that credentials of `generation` signed by saying that their token has expired. That
  // generation and any before it are not handed out again, and the source is read again: once for everyone
  // who reports the same generation, and no sooner than its backoff allows. Requests wait for that round as
  // they do for any other. Nothing is read when newer credentials are published already. The reactor calls
  // this, so it must not block.
  virtual void rejected(uint64_t generation) noexcept { (void)generation; }
  // S3 took a request that credentials of `generation` signed, after a rejection of older ones. A rejection
  // that follows is then read for at once again, not held back as one more in a row. Must not block.
  virtual void proven(uint64_t generation) noexcept { (void)generation; }
  // `changed` runs on the refresh worker after each round ends. It must not block. A source that renews
  // itself takes one listener and throws std::logic_error for a second.
  virtual void listen(std::function<void()> changed) { (void)changed; }
  // Ends the refresh and joins its worker. The last snapshot is still handed out until its cutoff.
  virtual void stop() noexcept {}
};

// One blocking read of a renewable source.
class S3CredentialFetcher {
public:
  virtual ~S3CredentialFetcher() = default;
  virtual std::string_view name() const = 0;  // Names the source in log lines.
  // Returns complete credentials with their expiry, and the role and account if the source names them, or
  // throws an ObjectStoreError: RETRY_EXHAUSTED when a later fetch may succeed, CONFIGURATION when only a
  // changed setup will, CANCELLED after `stop`. A message states a fixed reason and a status, never a key,
  // token, role, address, file content or reply text.
  virtual S3Credentials fetch(std::stop_token stop, std::chrono::steady_clock::time_point deadline,
                              std::string_view pinnedRole = {}) = 0;
};

// Settings for the container source, frozen when a store opens.
struct S3ContainerSettings {
  std::string relativeUri = "";  // AWS_CONTAINER_CREDENTIALS_RELATIVE_URI: a path and optional query under relativeOrigin.
  std::string fullUri = "";      // AWS_CONTAINER_CREDENTIALS_FULL_URI. Read only without a relative URI.
  std::string tokenFile = "";    // AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE. Reopened for every request.
  std::string token = "";        // AWS_CONTAINER_AUTHORIZATION_TOKEN. Read only without a token file.
  std::string relativeOrigin = "http://169.254.170.2";  // The ECS agent. A test names its own endpoint.
  std::string caFile = "";      // HTTPS uses system roots by default. Tests can supply private trust.
  static S3ContainerSettings environment();
};

// Throws a CONFIGURATION error for an unacceptable endpoint or HTTPS CA file. No network I/O.
std::unique_ptr<S3CredentialFetcher> s3ContainerCredentials(S3ContainerSettings settings);

struct S3ImdsSettings {
  std::string disabled = ""; // AWS_EC2_METADATA_DISABLED.
  std::string endpoint = ""; // AWS_EC2_METADATA_SERVICE_ENDPOINT.
  std::string mode = "";     // AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE.
  static S3ImdsSettings environment();
  std::string origin() const; // Validates and resolves the literal HTTP origin without I/O.
};

std::unique_ptr<S3CredentialFetcher> s3ImdsCredentials(S3ImdsSettings settings);

struct S3WebIdentitySettings {
  std::string roleArn;      // AWS_ROLE_ARN.
  std::string tokenFile;    // AWS_WEB_IDENTITY_TOKEN_FILE. Reopened for every request.
  std::string sessionName;  // AWS_ROLE_SESSION_NAME. An empty name is generated at open.
  std::string origin;       // The regional STS HTTPS origin.
  std::string caFile = "";    // Empty for system roots. Tests can supply private trust.
  static S3WebIdentitySettings environment(std::string_view region);
};

std::unique_ptr<S3CredentialFetcher> s3WebIdentityCredentials(S3WebIdentitySettings settings);

// The clocks and the pace of a refresh. A test replaces the clocks and shortens the recheck.
struct S3RefreshTuning {
  std::function<std::chrono::system_clock::time_point()> utc = [] { return std::chrono::system_clock::now(); };
  std::function<std::chrono::steady_clock::time_point()> steady = [] { return std::chrono::steady_clock::now(); };
  std::chrono::milliseconds recheck = std::chrono::seconds(1);  // The longest sleep between looks at both clocks.
};

// Fetches the first credentials, which takes up to one fetch round and ends early on `stop`, then renews them
// on a worker until stopped or destroyed. Throws what the first fetch threw. The role and account that the
// source first names stay fixed: once it names others, or none, nothing more is fetched and requests end with
// a CONFIGURATION error when the credentials in use run out.
std::shared_ptr<S3CredentialProvider> s3RefreshingCredentials(std::unique_ptr<S3CredentialFetcher> fetcher,
                                                              S3RefreshTuning tuning = {}, std::stop_token stop = {});

// The env source over values already read: keys that never change, checked here. A session token among them
// cannot renew itself, which one warning says.
std::shared_ptr<S3CredentialProvider> s3FixedCredentials(S3Credentials credentials);

// Throws a CONFIGURATION error unless this process's environment configures a renewable `source`. No network
// I/O. Nothing is checked for the env source: its keys are read, and missed, when a store opens.
void validateS3Credentials(S3CredentialSource source, std::string_view region);
// The provider for one store, from this process's environment as it is now.
std::shared_ptr<S3CredentialProvider> openS3Credentials(S3CredentialSource source, std::string_view region,
                                                       std::stop_token stop = {});

} // namespace luxir
