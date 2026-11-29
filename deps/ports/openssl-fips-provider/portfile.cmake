# The OpenSSL FIPS provider, built from the source release that NIST validated
# (OpenSSL FIPS Provider 3.5.9, FIPS 140-3 certificate #5586) the way its
# Security Policy prescribes: the unmodified release tarball, `./Configure
# enable-fips`, `make`.  A validated provider may be loaded by the same or a
# newer libcrypto, so Luxir keeps linking the current OpenSSL (the openssl
# overlay port) and loads this fips.so at runtime with --fips.
#
# Nothing from the triplet reaches this build on purpose: no -march, no
# sanitizer, no static linkage.  Any change to how the module is configured or
# compiled takes it outside the validated configuration.
#
# Installs:
#   lib/ossl-modules/fips.so             the provider
#   tools/openssl-fips-provider/bin/openssl, lib/libcrypto.so.3, lib/libssl.so.3
#                                        the same release's openssl app, for
#                                        `openssl fipsinstall` on the deployment host
set(VCPKG_BUILD_TYPE release)
set(VCPKG_POLICY_DLLS_IN_STATIC_LIBRARY enabled)
set(VCPKG_POLICY_EMPTY_INCLUDE_FOLDER enabled)
set(VCPKG_POLICY_SKIP_ABSOLUTE_PATHS_CHECK enabled)
set(VCPKG_POLICY_MISMATCHED_NUMBER_OF_BINARIES enabled)

vcpkg_download_distfile(ARCHIVE
    URLS "https://github.com/openssl/openssl/releases/download/openssl-${VERSION}/openssl-${VERSION}.tar.gz"
    FILENAME "openssl-${VERSION}.tar.gz"
    # sha256 603f5602e2eef00d77fbd429d34dcd5822bb301757a1bc9cdb24c670f1eb859a (the release's published digest)
    SHA512 c4c8136fd2c98d13bb85a57bfb0def25c906f47f1fe97675cd114594944eab957b5b81a3e0f48826e1a0f093afff5e83766b539d49768f6db68310fd678d7de6
)
# No patches: the module must be built from the release as published.
vcpkg_extract_source_archive(SOURCE_PATH ARCHIVE "${ARCHIVE}")

vcpkg_find_acquire_program(PERL)
find_program(MAKE make REQUIRED)
set(build_dir "${CURRENT_BUILDTREES_DIR}/${TARGET_TRIPLET}-rel")
file(REMOVE_RECURSE "${build_dir}")
file(MAKE_DIRECTORY "${build_dir}")

# A clean environment: vcpkg may export CFLAGS/LDFLAGS for the triplet.
set(clean_env "${CMAKE_COMMAND}" -E env --unset=CFLAGS --unset=CXXFLAGS --unset=CPPFLAGS --unset=LDFLAGS
    --unset=CC --unset=CXX)
vcpkg_execute_required_process(
    COMMAND ${clean_env} "${PERL}" "${SOURCE_PATH}/Configure" enable-fips
    WORKING_DIRECTORY "${build_dir}"
    LOGNAME "configure-${TARGET_TRIPLET}"
)
vcpkg_execute_build_process(
    COMMAND ${clean_env} "${MAKE}" "-j${VCPKG_CONCURRENCY}"
    WORKING_DIRECTORY "${build_dir}"
    LOGNAME "build-${TARGET_TRIPLET}"
)

file(INSTALL "${build_dir}/providers/fips.so" DESTINATION "${CURRENT_PACKAGES_DIR}/lib/ossl-modules")
file(INSTALL "${build_dir}/apps/openssl" DESTINATION "${CURRENT_PACKAGES_DIR}/tools/${PORT}/bin"
     FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
file(INSTALL "${build_dir}/libcrypto.so.3" "${build_dir}/libssl.so.3"
     DESTINATION "${CURRENT_PACKAGES_DIR}/tools/${PORT}/lib")

vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/LICENSE.txt")
