# Copyright 2020-2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)

set(LUXIR_CACHE_CORE_SOURCES
  luxir/store/cache/CacheEngine.cpp
  luxir/store/cache/CacheLoad.cpp
  luxir/store/cache/CacheOverflow.cpp
  luxir/store/cache/CacheReclaim.cpp
  luxir/store/cache/CacheHeadroom.cpp
  luxir/store/cache/CoverSet.cpp
  luxir/store/ScopeOwner.cpp
  luxir/store/CacheRound.cpp
  luxir/store/ReadSource.cpp
  luxir/store/RAMReadSource.cpp
  luxir/store/PreadReadSource.cpp
  luxir/store/FSReadHandle.cpp
  luxir/store/ReadIOPool.cpp
  luxir/store/ReadServiceQueue.cpp
)
set(_luxir_cache_source_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
get_filename_component(_luxir_cache_source_dir "${_luxir_cache_source_dir}" ABSOLUTE)
list(TRANSFORM LUXIR_CACHE_CORE_SOURCES PREPEND "${_luxir_cache_source_dir}/")
add_library(luxir_cache_core OBJECT ${LUXIR_CACHE_CORE_SOURCES})
target_include_directories(luxir_cache_core PUBLIC "${_luxir_cache_source_dir}")
target_link_libraries(luxir_cache_core PUBLIC Threads::Threads)

set(LUXIR_CACHE_CORE_SOURCES "${LUXIR_CACHE_CORE_SOURCES}" PARENT_SCOPE)
