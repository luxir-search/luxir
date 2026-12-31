// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace luxir {

// ALL serves the data and admin APIs (tests and --server.admin.combined).
enum class ListenerRole : uint8_t { ALL, DATA, ADMIN, SEARCH };

enum class ListenerSurface : uint8_t { DATA, ADMIN, DATA_ADMIN, SEARCH, HEALTH };

constexpr bool serves(ListenerRole role, ListenerSurface surface) {
  if (role == ListenerRole::ALL) return true;
  switch (surface) {
    case ListenerSurface::DATA: return role == ListenerRole::DATA;
    case ListenerSurface::ADMIN: return role == ListenerRole::ADMIN;
    case ListenerSurface::DATA_ADMIN: return role == ListenerRole::DATA || role == ListenerRole::ADMIN;
    case ListenerSurface::SEARCH: return role == ListenerRole::DATA || role == ListenerRole::SEARCH;
    case ListenerSurface::HEALTH: return true;
  }
  return false;
}

inline const char* listenerRoleName(ListenerRole role) {
  switch (role) {
    case ListenerRole::DATA: return "data";
    case ListenerRole::ADMIN: return "admin";
    case ListenerRole::SEARCH: return "search";
    case ListenerRole::ALL: break;
  }
  return "data+admin";
}

// Diagnostic suffix for an operation refused by this listener.
inline const char* wrongListenerSuffix(ListenerRole role) {
  if (role == ListenerRole::SEARCH) return " is not served on the search listener";
  return role == ListenerRole::DATA ? " is served on the admin listener" : " is served on the data listener";
}

}  // namespace luxir
