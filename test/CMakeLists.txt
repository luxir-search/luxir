# Copyright 2020-2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0

find_package(GTest CONFIG REQUIRED)
find_package(benchmark REQUIRED)

# CONFIGURE_DEPENDS: re-glob on build so a newly added test/helper .cpp is picked up
# without a manual reconfigure (otherwise new files link as undefined symbols).
file(GLOB_RECURSE Test_SOURCES CONFIGURE_DEPENDS *.cpp *.h)
list(FILTER Test_SOURCES EXCLUDE REGEX "/allocation_tests/")
# FIPS mode is process-wide and one-way; it gets its own executable.
list(FILTER Test_SOURCES EXCLUDE REGEX "/fips_tests/")
# Plugin sources build into their own libraries (luxir_add_plugin), not luxir_test.
list(FILTER Test_SOURCES EXCLUDE REGEX "/test/plugins/")

# The benchmarks (bench/) are about a tenth of the test build. Debug builds
# serve edit-build-test and the ASan gate, so they leave them out unless asked;
# optimized builds keep luxir_test --bench.
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(_luxir_bench_default OFF)
else()
  set(_luxir_bench_default ON)
endif()
option(LUXIR_TEST_BENCHMARKS "Compile the benchmarks (test/bench) into luxir_test"
       ${_luxir_bench_default})
# The cache core test and benchmark link only the cache object library.
list(FILTER Test_SOURCES EXCLUDE REGEX "/test/cache/")
add_subdirectory(cache)
# blas_lapack_test.cpp is a standalone program with its own main (below).
list(FILTER Test_SOURCES EXCLUDE REGEX "/blas_lapack_test\\.cpp$")
if(NOT LUXIR_TEST_BENCHMARKS)
  list(FILTER Test_SOURCES EXCLUDE REGEX "/bench/[^/]*\\.cpp$")
  # The object request harness also exercises a generated FS index in the ordinary suite.
  list(APPEND Test_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/bench/ObjectStoreBM.cpp")
endif()

add_executable(luxir_test ${Test_SOURCES})
set_source_files_properties(test/LuxirTest.cpp bench/ObjectStoreBM.cpp PROPERTIES
  COMPILE_DEFINITIONS "LUXIR_TEST_BENCHMARKS=$<BOOL:${LUXIR_TEST_BENCHMARKS}>")
target_include_directories(luxir_test PRIVATE .)
target_compile_options(luxir_test PRIVATE ${LUXIR_TEST_WARNING_OPTIONS})
luxir_line_tables_only(luxir_test)
target_link_libraries(luxir_test PRIVATE luxir_lib benchmark::benchmark GTest::gtest)
# HttpApiTest's helper (test/HttpReq.h) parses NDJSON with glaze (via luxir_lib) and
# drives the HTTP server with a header-only Boost.Beast client.
# uni-algo (vendored): AnalysisTest exercises Unicode case folding / NFKC / UAX#29
# segmentation directly to gate conformance before the real filters are built.
target_link_libraries(luxir_test PRIVATE uni_algo)

# Standalone check of the OpenBLAS overlay without a vector corpus: the
# library must be serial (vector builds partition GEMMs across TBB tasks and
# the query path must never queue behind a BLAS thread pool), its scratch
# buffers must serve concurrent callers, and the ten LAPACK entry points FAISS
# uses must have the LP64 ABI.  The dev-container image and tools/build-arm64
# compile the same source directly.  macOS links Accelerate instead.
if(NOT APPLE)
  find_package(OpenBLAS CONFIG REQUIRED)
  find_package(Threads REQUIRED)
  add_executable(blas_lapack_test blas_lapack_test.cpp)
  target_link_libraries(blas_lapack_test PRIVATE OpenBLAS::OpenBLAS Threads::Threads)
  if(NOT CMAKE_CROSSCOMPILING)
    luxir_runs_during_build(blas_lapack_test)
    add_custom_command(TARGET blas_lapack_test POST_BUILD COMMAND blas_lapack_test
                       COMMENT "Checking the OpenBLAS overlay")
  endif()
endif()

# gtest/benchmark and the shared test helpers join the heavy-header set
# (LUXIR_PCH_COMMON comes from the root CMake). The helpers pull in most of the
# engine's headers, which were nearly all of a test TU's compile: about 190 of
# the ~290 test TUs include them, and an engine header edit rebuilds those
# anyway; the other test TUs now rebuild with them. Precompiling them cut a
# test-only rebuild from 3,900 to 2,800 CPU seconds and halved the compile of
# a typical test file. A helper header in the PCH must include what it uses.
# Name the helpers through the include path: an absolute path would put the
# checkout's location in the PCH and stop worktrees sharing ccache objects.
target_precompile_headers(luxir_test PRIVATE
  ${LUXIR_PCH_COMMON}
  <gtest/gtest.h>
  <benchmark/benchmark.h>
  <test/LuxirTest.h>
  <test/TestUtils.h>
  <test/LocalReq.h>
  <test/CollectionHelper.h>
)

# Isolate allocation failure injection from the main tests and benchmarks. GNU
# --wrap intercepts the real allocator without changing production code.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_executable(response_allocation_failure_test
    allocation_tests/ResponseAllocationFailureTest.cpp)
  target_include_directories(response_allocation_failure_test PRIVATE .)
  target_link_libraries(response_allocation_failure_test PRIVATE luxir_plugins luxir_lib GTest::gtest_main)
  target_link_options(response_allocation_failure_test PRIVATE
    -Wl,--wrap=_Znwm -Wl,--wrap=_ZdlPv -Wl,--wrap=_ZdlPvm)
endif()

# FIPS mode against the staged, validated provider (CMakeLists.txt,
# luxir_fips_module). Skips itself where the provider is not built.
add_executable(fips_mode_test fips_tests/FipsModeTest.cpp)
target_include_directories(fips_mode_test PRIVATE .)
target_link_libraries(fips_mode_test PRIVATE luxir_lib GTest::gtest_main)
target_compile_definitions(fips_mode_test PRIVATE LUXIR_FIPS_STAGE_DIR="${CMAKE_BINARY_DIR}")
if(TARGET luxir_fips_module)
  add_dependencies(fips_mode_test luxir_fips_module)
endif()

set(LUXIR_TEST_X86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i.86)$")
  set(LUXIR_TEST_X86 ON)
endif()

# Compile the same exhaustive decoded-successor tests with AVX-512 forcibly
# unavailable so AVX2 hosts exercise the AVX2 path.
add_executable(decoded_successor_no_avx512_test
  basic_tests/DecodedSuccessorTest.cpp)
target_include_directories(decoded_successor_no_avx512_test PRIVATE .)
target_link_libraries(decoded_successor_no_avx512_test PRIVATE GTest::gtest_main)
if(LUXIR_TEST_X86)
  target_compile_options(decoded_successor_no_avx512_test PRIVATE -mno-avx512f)
endif()
target_compile_definitions(decoded_successor_no_avx512_test PRIVATE
  LUXIR_EXPECT_NO_AVX512=1)

# Compile the same tests without AVX-512 or AVX2 so the scalar portability path
# is exercised on SIMD hosts.
add_executable(decoded_successor_scalar_test
  basic_tests/DecodedSuccessorTest.cpp)
target_include_directories(decoded_successor_scalar_test PRIVATE .)
target_link_libraries(decoded_successor_scalar_test PRIVATE GTest::gtest_main)
if(LUXIR_TEST_X86)
  target_compile_options(decoded_successor_scalar_test PRIVATE
    -mno-avx512f -mno-avx2)
endif()
target_compile_definitions(decoded_successor_scalar_test PRIVATE
  LUXIR_EXPECT_SCALAR=1)

# The analysis ASCII kernels (AsciiScan.h) with AVX2 unavailable, so AVX2 hosts
# also exercise the SSE2 path the x86-64-v2 container build ships. The NEON
# path is covered by the arm64 build's luxir_test, the SWAR path everywhere.
if(LUXIR_TEST_X86)
  add_executable(ascii_scan_sse2_test
    basic_tests/AsciiScanTest.cpp)
  target_include_directories(ascii_scan_sse2_test PRIVATE .)
  target_link_libraries(ascii_scan_sse2_test PRIVATE GTest::gtest_main)
  target_compile_options(ascii_scan_sse2_test PRIVATE -mno-avx512f -mno-avx2)
endif()


# luxir_test runs its tests one at a time and they mostly wait, so ctest gets it
# in parts, which -j runs at once. Tests that compare timings run alone.
set(luxir_timing_tests "BackgroundGateBuildTest.*:SimpleQueryParserTest.timeGrowsWithTheInput:TypoToleranceTest.longText")
foreach(shard RANGE 0 7)
  add_test(NAME luxir_test_${shard} COMMAND luxir_test --gtest_brief=1 --gtest_print_time=0
           "--gtest_filter=-${luxir_timing_tests}" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  set_tests_properties(luxir_test_${shard} PROPERTIES
    ENVIRONMENT "GTEST_TOTAL_SHARDS=8;GTEST_SHARD_INDEX=${shard}")
endforeach()
add_test(NAME luxir_test_timing COMMAND luxir_test --gtest_brief=1 --gtest_print_time=0
         "--gtest_filter=${luxir_timing_tests}" WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
set_tests_properties(luxir_test_timing PROPERTIES RUN_SERIAL TRUE)
foreach(test_target IN ITEMS response_allocation_failure_test fips_mode_test
        decoded_successor_no_avx512_test decoded_successor_scalar_test ascii_scan_sse2_test)
  if(TARGET ${test_target})
    add_test(NAME ${test_target} COMMAND ${test_target} --gtest_brief=1 --gtest_print_time=0
             WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
  endif()
endforeach()
if(TARGET blas_lapack_test)
  add_test(NAME blas_lapack_test COMMAND blas_lapack_test)
endif()

# (luxir_smoke removed: it was migration scaffolding to run SmokeTest while luxir_test was
# still on the protobuf API. luxir_test now compiles SmokeTest.cpp on the concrete luxir::api,
# so the standalone target is redundant.)


function(download fname url hash)
  if(EXISTS "${fname}")
    file(SHA256 "${fname}" actual_hash)
    if(actual_hash STREQUAL hash)
      return()
    endif()
    file(REMOVE "${fname}")
  endif()
  file(DOWNLOAD "${url}" "${fname}.part" TIMEOUT 20 TLS_VERIFY ON STATUS result)
  list(GET result 0 status)
  if(status EQUAL 0)
    file(SHA256 "${fname}.part" actual_hash)
    if(actual_hash STREQUAL hash)
      file(RENAME "${fname}.part" "${fname}")
      return()
    endif()
    set(result "SHA256 mismatch: expected ${hash}, received ${actual_hash}")
  endif()
  file(REMOVE "${fname}.part")
  message(WARNING "Test data unavailable: ${url}: ${result}")
endfunction(download)

# Keep downloaded fixtures with the build, including across disposable containers.
set(LUXIR_TEST_DATA_DIR "${CMAKE_CURRENT_BINARY_DIR}/data")
file(MAKE_DIRECTORY "${LUXIR_TEST_DATA_DIR}")
set_property(SOURCE test/TestData.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "LUXIR_TEST_DATA_DIR=\"${LUXIR_TEST_DATA_DIR}\"")
# In-repo fixtures are copied too, so tests do not depend on __FILE__, which
# LUXIR_CCACHE_RELATIVE_PATHS makes relative.
configure_file(basic_tests/data/kstem_examples.txt "${LUXIR_TEST_DATA_DIR}/kstem_examples.txt" COPYONLY)
configure_file(bench/object-store-requests.json "${LUXIR_TEST_DATA_DIR}/object-store-requests.json" COPYONLY)
download("${LUXIR_TEST_DATA_DIR}/book.txt" https://www.gutenberg.org/files/2600/2600-0.txt e4bcf9042609b62c7de72a6f1b311f54c412943a9d641b7efcf79a464b5f31c8)

# Unicode 15.1.0 conformance files for AnalysisTest (must match uni-algo's
# pinned Unicode version: deps/uni-algo/include/uni_algo/impl/impl_unicode_version.h).
# If a download fails (offline), the conformance tests GTEST_SKIP rather than fail.
download("${LUXIR_TEST_DATA_DIR}/WordBreakTest-15.1.0.txt" https://www.unicode.org/Public/15.1.0/ucd/auxiliary/WordBreakTest.txt 69506b2253b8defb1f15b1476397376285cfda3bafd9304ee50d48bbfa0a2ab4)
download("${LUXIR_TEST_DATA_DIR}/CaseFolding-15.1.0.txt" https://www.unicode.org/Public/15.1.0/ucd/CaseFolding.txt 4e55acfdc32825a22e87670e9056a3bf94ad7c5400065778e9e10f8314372bcf)
download("${LUXIR_TEST_DATA_DIR}/DerivedNormalizationProps-15.1.0.txt" https://www.unicode.org/Public/15.1.0/ucd/DerivedNormalizationProps.txt 8875dccee2bc1a7c1fe568a3b502a9e78c9e0495afd96b6568b4294d0ed1f7e1)
