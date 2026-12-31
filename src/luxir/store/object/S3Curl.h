// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <arpa/inet.h>
#include <cstring>
#include <curl/curl.h>
#include <memory>
#include <openssl/x509_vfy.h>
#include <stdexcept>
#include <string>
#include <string_view>

// Curl handles, the process-wide curl setup and what a parsed URL host says about where a request goes,
// shared by the S3 transport and its credential fetchers.
namespace luxir::s3 {

// The literal name, which curl resolves to loopback itself. No other name is taken for a local one.
inline bool localhostName(std::string_view host) {
  return std::ranges::equal(host, std::string_view("localhost"), [](char a, char b) { return (a | 0x20) == b; });
}

// True when `host`, as curl's URL parser returns it, is the numeric IPv6 address `literal`.
inline bool ipv6Host(std::string_view host, const char* literal) {
  if (!host.starts_with('[') || !host.ends_with(']')) return false;
  in6_addr address;
  in6_addr wanted;
  return inet_pton(AF_INET6, std::string(host.substr(1, host.size() - 2)).c_str(), &address) == 1 &&
      inet_pton(AF_INET6, literal, &wanted) == 1 && !std::memcmp(&address, &wanted, sizeof(address));
}

// The address behind a numeric IPv4 host. Zero for anything else.
inline uint32_t ipv4Host(std::string_view host) {
  in_addr address;
  return inet_pton(AF_INET, std::string(host).c_str(), &address) == 1 ? ntohl(address.s_addr) : 0;
}

// A numeric address of this machine. Compared as a number: a name that resolves to one does not count.
inline bool loopbackAddress(std::string_view host) {
  return (ipv4Host(host) >> 24) == 127 || ipv6Host(host, "::1");
}

using Url = std::unique_ptr<CURLU, decltype(&curl_url_cleanup)>;
using Easy = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;
using Multi = std::unique_ptr<CURLM, decltype(&curl_multi_cleanup)>;

inline Easy easyHandle() {
  return Easy(curl_easy_init(), curl_easy_cleanup);
}

inline constexpr size_t caFileMaxBytes = 1 << 20; // Curl copies the bundle for each connection.

// A CA file as read when the client opened. Empty for the system trust store.
struct Trust {
  std::string pem; // Also fills curl's own store on hosts without system roots.
  std::unique_ptr<X509_STORE, decltype(&X509_STORE_free)> roots =
      std::unique_ptr<X509_STORE, decltype(&X509_STORE_free)>(nullptr, X509_STORE_free);
};

Trust loadTrust(const std::string& path, std::string_view failure);
CURLcode useTrust(CURL*, void* context, void* roots);

void bindTrust(const Trust& trust, auto&& option) {
  if (!trust.roots) return;
  curl_blob bundle{(void*)trust.pem.data(), trust.pem.size(), CURL_BLOB_NOCOPY};
  option(CURLOPT_CAINFO_BLOB, &bundle);
  option(CURLOPT_SSL_CTX_FUNCTION, &useTrust);
  option(CURLOPT_SSL_CTX_DATA, trust.roots.get());
}

struct CurlRuntime {
  CurlRuntime() {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) throw std::runtime_error("curl initialization failed");
    try {
      auto info = curl_version_info(CURLVERSION_NOW);
      if (!(info->features & CURL_VERSION_ASYNCHDNS)) throw std::runtime_error("S3 requires curl with asynchronous DNS");
      if (!(info->features & CURL_VERSION_SSL)) throw std::runtime_error("S3 requires curl with TLS support");
      auto easy = easyHandle();
      if (!easy) throw std::bad_alloc();
      if (curl_easy_setopt(easy.get(), CURLOPT_AWS_SIGV4, "aws:amz:us-east-1:s3") != CURLE_OK) {
        throw std::runtime_error("S3 requires curl with SigV4 support");
      }
    } catch (...) {
      curl_global_cleanup();
      throw;
    }
  }
  ~CurlRuntime() { curl_global_cleanup(); }
};

// Whoever holds a curl handle holds this too.
inline std::shared_ptr<const CurlRuntime> curlRuntime() {
  static auto runtime = std::make_shared<const CurlRuntime>();
  return runtime;
}

} // namespace luxir::s3
