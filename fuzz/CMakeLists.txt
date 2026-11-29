# Copyright 2020-2026 Yonik Seeley and Luxir contributors
# SPDX-License-Identifier: Apache-2.0

# The targets, as objects: self-registering, so they link as objects rather
# than through an archive that would drop their registrations.
file(GLOB LUXIR_FUZZ_TARGET_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/targets/*.cpp)
add_library(luxir_fuzz_targets OBJECT FuzzTarget.cpp ${LUXIR_FUZZ_TARGET_SOURCES})
target_include_directories(luxir_fuzz_targets PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(luxir_fuzz_targets PUBLIC luxir_lib)

# luxir_test replays every corpus file through its target (FuzzCorpusTest).
target_sources(luxir_test PRIVATE $<TARGET_OBJECTS:luxir_fuzz_targets>)
target_include_directories(luxir_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(luxir_test PRIVATE
  LUXIR_FUZZ_CORPUS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/corpus")

if(LUXIR_FUZZ)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "LUXIR_FUZZ needs clang (libFuzzer); use the clang-fuzz preset")
  endif()
  # One binary per target subdirectory of corpus/, named fuzz_<target>.
  file(GLOB _luxir_fuzz_corpora LIST_DIRECTORIES true ${CMAKE_CURRENT_SOURCE_DIR}/corpus/*)
  foreach(_dir ${_luxir_fuzz_corpora})
    if(IS_DIRECTORY ${_dir})
      get_filename_component(_name ${_dir} NAME)
      add_executable(fuzz_${_name} LibFuzzerMain.cpp $<TARGET_OBJECTS:luxir_fuzz_targets>)
      target_compile_definitions(fuzz_${_name} PRIVATE LUXIR_FUZZ_TARGET_NAME="${_name}")
      target_link_libraries(fuzz_${_name} PRIVATE luxir_fuzz_targets)
      target_link_options(fuzz_${_name} PRIVATE -fsanitize=fuzzer)
    endif()
  endforeach()
endif()
