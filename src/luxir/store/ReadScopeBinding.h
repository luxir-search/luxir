// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <utility>

namespace luxir {

class ReadScope;
inline thread_local ReadScope* currentReadScope = nullptr;

class ReadScopeBinding {
  ReadScope* previous;  // Restore a pointer only; the bound request may already be destroyed.
public:
  explicit ReadScopeBinding(ReadScope* scope) noexcept : previous(std::exchange(currentReadScope, scope)) {}
  ~ReadScopeBinding() { restore(); }
  ReadScopeBinding(const ReadScopeBinding&) = delete;
  ReadScopeBinding& operator=(const ReadScopeBinding&) = delete;
  void restore() const noexcept { currentReadScope = previous; }
};

template<class F>
decltype(auto) withReadScope(ReadScope* scope, F&& action) {
  ReadScopeBinding binding(scope);
  return std::forward<F>(action)();
}

} // namespace luxir
