// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// FIPS mode.  Luxir's cryptography is OpenSSL's: TLS on every listener and on
// the replication client.  FIPS mode loads the OpenSSL FIPS provider (fips.so,
// built from a validated source release, see docs/guide/security.md) with the
// fipsmodule.cnf that `openssl fipsinstall` wrote for it on this host, and
// makes "fips=yes" the default property query, so a non-approved algorithm
// fails to fetch instead of running.

#include <string>

#include "luxir/LuxirConfig.h"

namespace luxir {

// Enables FIPS mode process-wide.  Call once, before any other OpenSSL use.
// Returns a description of the loaded provider ("OpenSSL FIPS Provider
// 3.5.9 ..."); throws std::runtime_error when the provider cannot be loaded,
// fails its self tests, or approved-only operation cannot be verified.
std::string enableFips(const FipsConfig& config);

// Whether approved-only operation is in effect (enableFips succeeded).
bool fipsEnabled();

}  // namespace luxir
