// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/ApiError.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <system_error>

#include <boost/system/system_error.hpp>

#include "luxir/util/log.h"

namespace luxir {

namespace {

// A short reference that is unique enough to grep the log for: a per-process
// random prefix mixed with a counter, so two failures never share one and the
// reference reveals nothing about the process.
std::string nextErrorRef() {
  static const uint64_t seed = [] {
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
    x ^= (uint64_t)(uintptr_t)&x;
    return x;
  }();
  static std::atomic<uint64_t> counter{0};
  uint64_t z = seed + counter.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL;
  // splitmix64 finalizer
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  z ^= z >> 31;
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)z);
  return std::string(buf);
}

}  // namespace

bool reportsSystemError(const std::exception& e) {
  return dynamic_cast<const std::system_error*>(&e) != nullptr ||
         dynamic_cast<const boost::system::system_error*>(&e) != nullptr;
}

ErrorInfo unclassifiedError(ErrorKind fallback, std::string_view code, std::string_view detail,
                            bool keepDetail) {
  if (keepDetail) return {fallback, std::string(code), std::string(detail)};
  std::string ref = nextErrorRef();
  if (fallback == ErrorKind::INTERNAL || fallback == ErrorKind::UNKNOWN) {
    LOG_ERROR("{} error (ref {}): {}", errorKindName(fallback), ref, detail);
  } else {
    LOG_WARN("{} error (ref {}): {}", errorKindName(fallback), ref, detail);
  }
  // "internal error (ref ...)", "invalid request error (ref ...)"
  std::string message(errorKindName(fallback));
  for (char& c : message) if (c == '_') c = ' ';
  message.append(" error (ref ").append(ref).append(")");
  return {fallback, std::string(code), std::move(message)};
}

}  // namespace luxir
