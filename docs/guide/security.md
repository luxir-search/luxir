# Security

Luxir runs behind your application, like a database. Your application decides
who may search and change what: Luxir has no users, roles or API keys of its
own. Its security model is network placement plus transport security:
listeners bind loopback unless told otherwise, administration runs on separate ports that you can firewall apart
from client traffic, every listener and the replication client speak TLS, and
error responses do not carry internal detail. FIPS mode restricts all of it to
FIPS-approved cryptography from a validated module.

## Listeners

| Listener | Default port | Binds | Serves |
|---|---:|---|---|
| HTTP data | 9400 | `--server.host` (`127.0.0.1`) | search, update, health, collection and tenant lists, schema reads |
| gRPC data | 9401 | `--server.host` | `Searcher`, `Indexer`, `Admin/GetSchema` |
| HTTP admin | 9402 | `--server.admin.host` (`127.0.0.1`) | collection lifecycle, schema writes, `_stats`, `/metrics`, `_snapshot`, `/_replication` |
| gRPC admin | 9403 | `--server.admin.host` | the rest of `luxir.Admin` |
| HTTP search | disabled | `--server.search.host` (`127.0.0.1`) | `GET` or `POST /collections/{collection}/_search`, `GET /health`, `GET /ready` |
| gRPC search | disabled | `--server.search.host` | `luxir.Searcher/Search` and the standard gRPC health service |

To serve clients on other hosts, set `--server.host 0.0.0.0` (or one
interface's address). Leave `--server.admin.host` on loopback unless followers
or a monitoring system must reach it, and then bind it to a management
interface. Anyone who reaches an admin listener can delete collections and
download raw index files; anyone who reaches a data listener can read and
write every collection.

The data listeners answer admin routes with 404 `wrong_listener` (gRPC:
`UNIMPLEMENTED`), so a misdirected client gets a clear error instead of
silently reaching the wrong surface. `--server.admin.combined` serves
everything on the data listeners; it exists for single-host development.

Enable the search-only listeners with `--server.search.http.port` for HTTP or
`--server.search.grpc.port` for gRPC. Use them behind a proxy or gateway, or on a
trusted network. Anyone who can connect can run any search on any collection
reachable by the search API. Luxir has no API keys or per-collection
permissions. Apply access and query restrictions at the gateway if you need
them. The search listeners refuse other routes with 404 `wrong_listener`
over HTTP and `UNIMPLEMENTED` over gRPC.

`--server.grpc.reflection` enables descriptor reflection on the data and admin
listeners only.

## TLS

```sh
luxir --server.host 0.0.0.0 --tls.cert server.pem --tls.key server.key
```

`--tls.cert` (a PEM chain, leaf first) and `--tls.key` turn on TLS for every
listener. Plaintext connections to a TLS listener fail. Every listener
reads the files again and picks up a renewed certificate within ten minutes,
without a restart; open connections are not interrupted.

| Option | Default | Purpose |
|---|---|---|
| `--tls.cert`, `--tls.key` | empty (plaintext) | Server certificate chain and private key |
| `--tls.client-ca` | empty | Require client certificates signed by this PEM bundle (mutual TLS) |
| `--tls.min-version` | `1.2` | Lowest protocol version, `1.2` or `1.3` |
| `--tls.ciphers` | ECDHE with AES-GCM | TLS 1.2 cipher list, OpenSSL syntax |
| `--tls.ciphersuites` | `TLS_AES_256_GCM_SHA384:TLS_AES_128_GCM_SHA256` | TLS 1.3 suites |

The defaults allow only forward-secret AEAD suites, all FIPS approved.
Compression and renegotiation are off.

With `--tls.client-ca`, every connection must present a certificate that
chains to that bundle. This authenticates the connection's peer as holding a
certificate from your CA; Luxir does not map certificate identities to
permissions.

### Replication over TLS

A follower uses TLS when its source or peers are `https://` URLs:

```sh
luxir --replicate-from https://writer.internal:9402 \
  --replication.tls.ca ca.pem \
  --replication.tls.cert follower.pem --replication.tls.key follower.key \
  --store.backend=fs --store.data-dir=/data/reader
```

The follower verifies the source's certificate against `--replication.tls.ca`
(or the system trust store) and checks the host name or IP address in the URL
against it. `--replication.tls.cert` and `--replication.tls.key` are the
client certificate for a source started with `--tls.client-ca`. Mutual TLS on
the source's admin listener is the recommended way to admit followers.

## FIPS mode

```sh
luxir --fips --fips.module-dir /opt/luxir/lib/ossl-modules ...
```

Luxir's cryptography is OpenSSL's. `--fips` loads the OpenSSL FIPS provider
before anything else runs, makes `fips=yes` the default property query, and
checks that a non-approved algorithm (MD5) cannot be fetched. Startup fails if
the provider is missing, its integrity or self tests fail, or approved-only
operation cannot be confirmed. `GET /` reports `"fips": true` and the startup
log names the provider and its version.

The provider is `fips.so` from the **OpenSSL FIPS Provider 3.5.9**, which holds
FIPS 140-3 certificate #5586. The `openssl-fips-provider` dependency builds it
from the unmodified 3.5.9 release the way that release's Security Policy
prescribes (`./Configure enable-fips`, `make`), separately from the OpenSSL
library Luxir links. A validated provider may be loaded by the same or a newer
OpenSSL library; Luxir's library is newer. Check the certificate's status on
the NIST CMVP site before relying on it.

On each host, after installing `fips.so` and before the first `--fips` start,
generate the module configuration with the same release's `openssl` program
(installed beside the provider under `tools/openssl-fips-provider`):

```sh
LD_LIBRARY_PATH=tools/openssl-fips-provider/lib \
  tools/openssl-fips-provider/bin/openssl fipsinstall \
  -module /opt/luxir/lib/ossl-modules/fips.so \
  -out /opt/luxir/lib/ossl-modules/fipsmodule.cnf
```

`fipsinstall` runs the module's self tests and records its integrity MAC.
Regenerate it whenever `fips.so` changes, and generate it on the target host
rather than copying it from a build machine.

| Option | Default | Purpose |
|---|---|---|
| `--fips` | off | Approved algorithms only, from the FIPS provider |
| `--fips.module-dir` | `lib/ossl-modules` beside `bin/luxir` | Directory holding `fips.so` |
| `--fips.config` | `<module-dir>/fipsmodule.cnf` | The file `openssl fipsinstall` wrote |

In FIPS mode the TLS defaults above are unchanged: they are all approved. A
`--tls.ciphers` or `--tls.ciphersuites` entry that is not approved is
unavailable, and if none remain, startup fails.

## Errors

Error responses carry a kind, a stable `code`, and a message. A client error
(a bad request, a missing collection, a full budget) has a message written for
the client. An internal error - an I/O failure, corruption, or an unexpected
exception from the engine, the operating system, or a library - keeps its
`code` but its message is only `internal error (ref 3f9c...)`. The reference
is random per failure, and the full text, which can name files and hosts, is
logged with the same reference. Search the log for the reference to diagnose
it. Operating-system errors (`std::system_error`, filesystem errors) are
redacted the same way even when they happen while a request is parsed.

A collection that failed to load reports the failure only when it is a
checksum or client-facing error, which names files but not paths; otherwise
it reports `failed to load (see server log)`.
