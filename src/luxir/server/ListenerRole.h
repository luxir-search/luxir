// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

// Which half of the API a listener serves.  DATA is search, update and the
// read-only views clients need; ADMIN is collection lifecycle, schema
// changes, cache control, stats and metrics, and replication and snapshots.
// ALL serves both (tests and --server.admin.combined).
enum class ListenerRole : uint8_t { ALL, DATA, ADMIN };

inline bool servesData(ListenerRole role) { return role != ListenerRole::ADMIN; }
inline bool servesAdmin(ListenerRole role) { return role != ListenerRole::DATA; }

inline const char* listenerRoleName(ListenerRole role) {
  switch (role) {
    case ListenerRole::DATA: return "data";
    case ListenerRole::ADMIN: return "admin";
    case ListenerRole::ALL: break;
  }
  return "data+admin";
}

}  // namespace luxir
