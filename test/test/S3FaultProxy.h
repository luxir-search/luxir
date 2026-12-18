// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <memory>
#include <string>
#include <string_view>

namespace luxir::test {

class S3FaultProxy {
public:
  enum Fault { UNAVAILABLE, THROTTLED, TIMED_OUT, REDIRECT, CLOSE_BEFORE_REPLY, CLOSE_BEFORE_BODY, CLOSE_IN_BODY, RANGE_INTERVAL, RANGE_TOTAL, DELAY, RESPONSE, CLOSE_IN_REQUEST_BODY, LOSE_REPLY, RESPOND_AFTER_APPLY };
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
public:
  explicit S3FaultProxy(std::string_view upstream = {});
  ~S3FaultProxy();
  std::string endpoint() const;
  void next(Fault fault, size_t count = 1, std::chrono::milliseconds delay = std::chrono::milliseconds(0));
  void respond(unsigned status, std::string body, std::string region = {}, bool truncated = false);
  void respondAfterApply(unsigned status, std::string body);
  void releaseDelayed();
  void dropConnections(size_t count);
  struct Counts {
    size_t puts = 0;
    size_t gets = 0;
    size_t heads = 0;
    size_t lists = 0;
  };
  Counts counts() const;
  size_t requests() const;
  size_t connections() const;
  size_t inFlight() const;
};

} // namespace luxir::test
