# Copyright 2020-2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.25)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(LuxirCache LANGUAGES CXX)
  set(CMAKE_CXX_STANDARD 26)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  enable_testing()
  add_subdirectory(../../src/luxir/store/cache cache_core)
endif()

# mincore and the page residency tests use Linux semantics.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(GTest CONFIG REQUIRED)
  add_executable(cache_core_test standalone/cache_core_test.cpp)
  target_link_libraries(cache_core_test PRIVATE luxir_cache_core GTest::gtest_main)
  target_compile_options(cache_core_test PRIVATE ${LUXIR_TEST_WARNING_OPTIONS})
  add_test(NAME cache_core_test COMMAND cache_core_test --gtest_brief=1 --gtest_print_time=0)

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
    add_executable(cache_core_bench EXCLUDE_FROM_ALL standalone/cache_core_bench.cpp)
    target_link_libraries(cache_core_bench PRIVATE luxir_cache_core)
  endif()
endif()
