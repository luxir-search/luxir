# Dependencies for the clang-fuzz preset: built by clang (CC/CXX from
# deps/make_deps.sh's clang-asan variant) against libstdc++ like every other
# triplet, with ASan, so libFuzzer targets see instrumented allocations end to
# end.  Host tools come from x64-linux-luxir-native-host.
list(APPEND VCPKG_HASH_ADDITIONAL_FILES "${CMAKE_CURRENT_LIST_FILE}")
include("${CMAKE_CURRENT_LIST_DIR}/x64-linux-luxir-native.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/common/asan.cmake")
