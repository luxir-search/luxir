// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Throwaway PKI for TLS tests, generated at runtime so no key material is
// checked in: a CA, a server certificate for localhost / 127.0.0.1, and a
// client certificate, all ECDSA P-256 signed by the CA, written as PEM files
// into a temporary directory that is removed with the object.

#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "luxir/LuxirConfig.h"
#include "luxir/util/Uuid.h"

namespace luxir::test {

class TlsTestCerts {
  struct KeyFree { void operator()(EVP_PKEY* k) const { EVP_PKEY_free(k); } };
  struct CertFree { void operator()(X509* c) const { X509_free(c); } };
  using Key = std::unique_ptr<EVP_PKEY, KeyFree>;
  using Cert = std::unique_ptr<X509, CertFree>;

  static Key newKey() {
    Key key(EVP_PKEY_Q_keygen(nullptr, nullptr, "EC", "P-256"));
    if (!key) throw std::runtime_error("keygen failed");
    return key;
  }

  static void addExt(X509* cert, X509* issuer, int nid, const char* value) {
    X509V3_CTX ctx;
    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, issuer, cert, nullptr, nullptr, 0);
    X509_EXTENSION* ext = X509V3_EXT_conf_nid(nullptr, &ctx, nid, value);
    if (!ext) throw std::runtime_error("bad extension");
    X509_add_ext(cert, ext, -1);
    X509_EXTENSION_free(ext);
  }

  static Cert newCert(const char* cn, EVP_PKEY* key, X509* issuer, EVP_PKEY* issuerKey, long serial) {
    Cert cert(X509_new());
    X509_set_version(cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(cert.get()), serial);
    X509_gmtime_adj(X509_getm_notBefore(cert.get()), -3600);
    X509_gmtime_adj(X509_getm_notAfter(cert.get()), 24 * 3600);
    X509_set_pubkey(cert.get(), key);
    X509_NAME* name = X509_get_subject_name(cert.get());
    X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_ASC, (const unsigned char*)cn, -1, -1, 0);
    X509_set_issuer_name(cert.get(), issuer ? X509_get_subject_name(issuer) : name);
    X509* signer = issuer ? issuer : cert.get();
    if (!issuer) {
      addExt(cert.get(), signer, NID_basic_constraints, "critical,CA:TRUE");
      addExt(cert.get(), signer, NID_key_usage, "critical,keyCertSign,cRLSign");
    } else {
      addExt(cert.get(), signer, NID_basic_constraints, "critical,CA:FALSE");
      addExt(cert.get(), signer, NID_subject_alt_name, "DNS:localhost,IP:127.0.0.1");
      addExt(cert.get(), signer, NID_ext_key_usage, "serverAuth,clientAuth");
    }
    if (!X509_sign(cert.get(), issuerKey ? issuerKey : key, EVP_sha256())) throw std::runtime_error("sign failed");
    return cert;
  }

  void write(const std::string& file, X509* cert, EVP_PKEY* key) {
    FILE* f = std::fopen(file.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + file);
    bool ok = cert ? PEM_write_X509(f, cert) : PEM_write_PrivateKey(f, key, nullptr, nullptr, 0, nullptr, nullptr);
    std::fclose(f);
    if (!ok) throw std::runtime_error("PEM write failed");
  }

public:
  std::filesystem::path dir;
  std::string caCert, serverCert, serverKey, clientCert, clientKey;

  TlsTestCerts() {
    dir = std::filesystem::temp_directory_path() / ("luxir-tls-" + newUuid());
    std::filesystem::create_directories(dir);
    auto path = [&](const char* name) { return (dir / name).string(); };
    caCert = path("ca.pem"), serverCert = path("server.pem"), serverKey = path("server.key");
    clientCert = path("client.pem"), clientKey = path("client.key");
    Key caKey = newKey(), sKey = newKey(), cKey = newKey();
    Cert ca = newCert("luxir test CA", caKey.get(), nullptr, nullptr, 1);
    Cert server = newCert("localhost", sKey.get(), ca.get(), caKey.get(), 2);
    Cert client = newCert("luxir test client", cKey.get(), ca.get(), caKey.get(), 3);
    write(caCert, ca.get(), nullptr);
    write(serverCert, server.get(), nullptr);
    write(serverKey, nullptr, sKey.get());
    write(clientCert, client.get(), nullptr);
    write(clientKey, nullptr, cKey.get());
  }
  ~TlsTestCerts() {
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);
  }

  // Server TLS; mutual requires client certificates signed by the CA.
  TlsConfig server(bool mutual = false) const {
    TlsConfig tls;
    tls.cert = serverCert;
    tls.key = serverKey;
    if (mutual) tls.ca = caCert;
    return tls;
  }
  // Client TLS that trusts the CA; withCert presents the client certificate.
  TlsConfig client(bool withCert = false) const {
    TlsConfig tls;
    tls.ca = caCert;
    if (withCert) {
      tls.cert = clientCert;
      tls.key = clientKey;
    }
    return tls;
  }
};

}  // namespace luxir::test
