// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "S3Curl.h"
#include "ObjectStore.h"

#include <array>
#include <openssl/err.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>

namespace luxir::s3 {
namespace {

// Leaves the caller's OpenSSL error queue as it found it, however the scope ends.
struct ErrorMark {
  ErrorMark() { ERR_set_mark(); }
  ~ErrorMark() { ERR_pop_to_mark(); }
};

} // namespace

Trust loadTrust(const std::string& path, std::string_view failure) {
  Trust trust;
  if (path.empty()) return trust;
  auto& [pem, roots] = trust;
  ErrorMark mark;
  auto fail = [&] {
    throw ObjectStoreError(ObjectStoreError::Kind::CONFIGURATION, std::string(failure));
  };
  using Bio = std::unique_ptr<BIO, decltype(&BIO_free)>;
  Bio file(BIO_new_file(path.c_str(), "rb"), BIO_free);
  std::array<char, 4096> chunk;
  int got = -1;
  while (file && (got = BIO_read(file.get(), chunk.data(), (int)chunk.size())) > 0) {
    pem.append(chunk.data(), (size_t)got);
    if (pem.size() > caFileMaxBytes) fail();
  }
  if (got != 0 || pem.empty()) fail(); // A read error is negative, also after whole certificates.
  Bio bio(BIO_new_mem_buf(pem.data(), (int)pem.size()), BIO_free);
  roots.reset(X509_STORE_new());
  if (!bio || !roots) throw std::bad_alloc();
  // As curl does for its own store: any certificate of the bundle anchors a chain, not only a self-signed root.
  X509_STORE_set_flags(roots.get(), X509_V_FLAG_PARTIAL_CHAIN);
  auto noPassword = [](char*, int, int, void*) { return -1; }; // An encrypted block fails here. It never prompts.
  size_t count = 0;
  while (auto* cert = PEM_read_bio_X509(bio.get(), nullptr, noPassword, nullptr)) {
    bool added = X509_STORE_add_cert(roots.get(), cert) == 1;
    X509_free(cert);
    if (!added) fail();
    ++count;
  }
  // The reader stops at the end of the bundle or at a block it cannot decode.
  auto last = ERR_peek_last_error();
  if (!count || ERR_GET_LIB(last) != ERR_LIB_PEM || ERR_GET_REASON(last) != PEM_R_NO_START_LINE) fail();
  return trust;
}

// Curl calls this for each new TLS connection, after filling its own store, which verification then ignores.
// A failure is a configuration error raised before anything is sent.
CURLcode useTrust(CURL*, void* context, void* roots) {
  bool set = SSL_CTX_set1_verify_cert_store((SSL_CTX*)context, (X509_STORE*)roots) == 1;
  return set ? CURLE_OK : CURLE_SSL_CACERT_BADFILE;
}

} // namespace luxir::s3
