// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/Fips.h"

#include <filesystem>
#include <memory>
#include <stdexcept>

#include <openssl/bio.h>
#include <openssl/conf.h>
#include <openssl/core_names.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/provider.h>

namespace luxir {

namespace {

std::string opensslReason() {
  std::string reason;
  while (unsigned long e = ERR_get_error()) {
    char buf[256];
    ERR_error_string_n(e, buf, sizeof(buf));
    if (!reason.empty()) reason += "; ";
    reason += buf;
  }
  return reason.empty() ? "no OpenSSL error recorded" : reason;
}

[[noreturn]] void fail(const std::string& what) {
  throw std::runtime_error(what + ": " + opensslReason());
}

std::string providerParam(OSSL_PROVIDER* provider, const char* key) {
  const char* value = nullptr;
  OSSL_PARAM params[] = {OSSL_PARAM_construct_utf8_ptr(key, (char**)&value, 0), OSSL_PARAM_construct_end()};
  if (OSSL_PROVIDER_get_params(provider, params) != 1 || value == nullptr) return "?";
  return value;
}

}  // namespace

std::string enableFips(const FipsConfig& config) {
  namespace fs = std::filesystem;
  std::string moduleDir = config.module_dir;
  if (moduleDir.empty()) {
    // Beside the binary, as builds and release archives lay it out:
    // <prefix>/bin/luxir and <prefix>/lib/ossl-modules/fips.so.
    std::error_code ec;
    auto exe = fs::read_symlink("/proc/self/exe", ec);
    auto beside = exe.parent_path().parent_path() / "lib" / "ossl-modules";
    if (!ec && fs::exists(beside / "fips.so")) moduleDir = beside.string();
  }
  if (!moduleDir.empty()) {
    if (!fs::exists(fs::path(moduleDir) / "fips.so")) {
      throw std::runtime_error("no fips.so in --fips.module-dir " + moduleDir);
    }
    if (OSSL_PROVIDER_set_default_search_path(nullptr, moduleDir.c_str()) != 1) fail("cannot set module dir");
  }
  std::string moduleConfig = !config.config.empty() ? config.config
                             : !moduleDir.empty()   ? (fs::path(moduleDir) / "fipsmodule.cnf").string()
                                                    : std::string();
  if (moduleConfig.empty()) throw std::runtime_error("--fips needs --fips.config or --fips.module-dir");
  if (!fs::exists(moduleConfig)) {
    throw std::runtime_error("no fipsmodule.cnf at " + moduleConfig +
                             " (generate it on this host with `openssl fipsinstall`)");
  }

  // The same shape as an openssl.cnf that includes the module's config: the
  // fips provider (its section, fips_sect, comes from fipsmodule.cnf) and base
  // (encoders and decoders, which the FIPS provider does not carry), with
  // fips=yes as the default property query.  Loaded from memory, so the
  // system openssl.cnf plays no part.
  std::string cnf =
      "openssl_conf = openssl_init\n"
      ".include " + moduleConfig + "\n"
      "[openssl_init]\n"
      "providers = provider_sect\n"
      "alg_section = algorithm_sect\n"
      "[provider_sect]\n"
      "fips = fips_sect\n"
      "base = base_sect\n"
      "[base_sect]\n"
      "activate = 1\n"
      "[algorithm_sect]\n"
      "default_properties = fips=yes\n";
  CONF* conf = NCONF_new_ex(nullptr, nullptr);
  BIO* bio = BIO_new_mem_buf(cnf.data(), (int)cnf.size());
  long line = 0;
  bool loaded = conf && bio && NCONF_load_bio(conf, bio, &line) > 0 &&
                CONF_modules_load(conf, nullptr, 0) > 0;
  BIO_free(bio);
  NCONF_free(conf);
  if (!loaded) fail("cannot load the FIPS provider with " + moduleConfig);

  // Already active, so this is a second reference. Unless it is released,
  // OpenSSL cannot free the module at exit; the first one keeps FIPS mode on.
  std::unique_ptr<OSSL_PROVIDER, decltype(&OSSL_PROVIDER_unload)> fips(OSSL_PROVIDER_load(nullptr, "fips"),
                                                                       &OSSL_PROVIDER_unload);
  if (!fips || OSSL_PROVIDER_self_test(fips.get()) != 1) fail("FIPS provider self test failed");
  if (EVP_default_properties_enable_fips(nullptr, 1) != 1) fail("cannot require fips=yes");

  // Approved-only operation, checked rather than assumed: SHA-256 must come
  // from the FIPS provider and MD5 must not be available at all.
  EVP_MD* sha256 = EVP_MD_fetch(nullptr, "SHA2-256", nullptr);
  bool approved = sha256 && OSSL_PROVIDER_get0_name(EVP_MD_get0_provider(sha256)) == std::string("fips");
  EVP_MD_free(sha256);
  EVP_MD* md5 = EVP_MD_fetch(nullptr, "MD5", nullptr);
  bool md5Refused = md5 == nullptr;
  EVP_MD_free(md5);
  ERR_clear_error();
  if (!approved || !md5Refused) throw std::runtime_error("FIPS provider loaded but non-approved algorithms remain available");

  return providerParam(fips.get(), OSSL_PROV_PARAM_NAME) + " " + providerParam(fips.get(), OSSL_PROV_PARAM_VERSION) +
         " (" + providerParam(fips.get(), OSSL_PROV_PARAM_BUILDINFO) + ")";
}

bool fipsEnabled() {
  return EVP_default_properties_is_fips_enabled(nullptr) == 1;
}

}  // namespace luxir
