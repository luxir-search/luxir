// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Error classification.  Every failure that can reach a client resolves to an
// ErrorInfo {kind, code, message}: kind is the coarse class that picks the
// transport status, code is the stable machine key, message is human detail.
// An error may also carry named fields: values a caller acts on (for
// example the node to send a refused update to), rendered as the error's
// "fields" object (HTTP JSON) and luxir.Error.fields (protobuf).
// The value is owning and transport-independent, so it can cross threads (the
// update graph, streaming accumulators) and be rendered by HTTP, gRPC, and the
// in-band response messages alike.  Exceptions are one way to produce it: an
// ApiError knows its classification at the throw site; a bare std::exception
// is classified by the catching phase's fallback kind.

#include <cstddef>
#include <cstdint>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luxir {

// Mirrors luxir.Error.Kind value for value (api/build.h asserts the
// pairing).  Default transport mapping, refined per code by the transports:
//   INVALID_REQUEST      HTTP 400  gRPC INVALID_ARGUMENT
//   NOT_FOUND            HTTP 404  gRPC NOT_FOUND
//   ALREADY_EXISTS       HTTP 409  gRPC ALREADY_EXISTS
//   FAILED_PRECONDITION  HTTP 403  gRPC FAILED_PRECONDITION
//   RESOURCE_EXHAUSTED   HTTP 429  gRPC RESOURCE_EXHAUSTED
//   UNAVAILABLE          HTTP 503  gRPC UNAVAILABLE
//   INTERNAL             HTTP 500  gRPC INTERNAL
enum class ErrorKind : uint8_t {
  UNKNOWN = 0,
  INVALID_REQUEST = 1,
  NOT_FOUND = 2,
  ALREADY_EXISTS = 3,
  FAILED_PRECONDITION = 4,
  RESOURCE_EXHAUSTED = 5,
  UNAVAILABLE = 6,
  INTERNAL = 7,  // the last kind: ERROR_KINDS counts through it
};
inline constexpr size_t ERROR_KINDS = (size_t)ErrorKind::INTERNAL + 1;

// The kind's wire spelling; doubles as the code of an unclassified failure.
constexpr std::string_view errorKindName(ErrorKind kind) {
  switch (kind) {
    case ErrorKind::INVALID_REQUEST: return "invalid_request";
    case ErrorKind::NOT_FOUND: return "not_found";
    case ErrorKind::ALREADY_EXISTS: return "already_exists";
    case ErrorKind::FAILED_PRECONDITION: return "failed_precondition";
    case ErrorKind::RESOURCE_EXHAUSTED: return "resource_exhausted";
    case ErrorKind::UNAVAILABLE: return "unavailable";
    case ErrorKind::INTERNAL: return "internal";
    case ErrorKind::UNKNOWN: break;
  }
  return "unknown";
}

// Named values an error carries beyond its kind, code and message, in the
// order they are rendered. Names are snake_case; values are strings.
using ErrorFields = std::vector<std::pair<std::string, std::string>>;

struct ErrorInfo {
  ErrorKind kind = ErrorKind::INTERNAL;
  std::string code;     // stable machine key, snake_case ("collection_not_found")
  std::string message;  // human detail; wording is not part of the contract
  ErrorFields fields = {};  // part of the contract, like code

  // An error of `kind` with no more specific code than the kind itself.
  static ErrorInfo of(ErrorKind kind, std::string message) {
    return {kind, std::string(errorKindName(kind)), std::move(message)};
  }
};

// An exception that carries its classification.  Throw it (or a subclass)
// where the failure's class is known; the transports render it as-is.
class ApiError : public std::runtime_error {
public:
  ErrorKind kind;
  std::string code;
  // The text is for the log only (an I/O failure that names a path): clients
  // get the kind and code with a reference instead (classifyException).
  bool redact = false;
  ErrorFields fields;

  ApiError(ErrorKind kind, std::string code, const std::string& message, ErrorFields fields = {})
    : std::runtime_error(message), kind(kind), code(std::move(code)), fields(std::move(fields)) {}
  explicit ApiError(const ErrorInfo& info) : ApiError(info.kind, info.code, info.message, info.fields) {}

  ErrorInfo info() const { return {kind, code, what(), fields}; }
};

// Codes reserved for plugins that coordinate which node writes a collection
// (PluginNodeState::checkUpdate and checkWriterPrecondition). The engine
// answers both with HTTP 409 (FAILED_PRECONDITION over gRPC); no engine
// failure uses them. kNotWriter: this node does not write the collection
// (any more). kEpochStale: it does, but not under the writer generation the
// request expected.
inline constexpr const char* kNotWriter = "not_writer";
inline constexpr const char* kEpochStale = "epoch_stale";

inline constexpr const char* kSchemaGenerationConflict = "schema_generation_conflict";
inline constexpr const char* kSettingsDiffer = "settings_differ";

// The request as written cannot be served.
class RequestError : public ApiError {
public:
  explicit RequestError(const std::string& message, std::string code = "invalid_request")
    : ApiError(ErrorKind::INVALID_REQUEST, std::move(code), message) {}
};

// A document that cannot be indexed as given: a value its field rejects by
// type, shape, or cardinality.  invalid_value unless the site says more.
class DocumentError : public ApiError {
public:
  explicit DocumentError(const std::string& message, std::string code = "invalid_value")
    : ApiError(ErrorKind::INVALID_REQUEST, std::move(code), message) {}
};

// A request outgrew a size or memory ceiling.
class ResourceExhaustedError : public ApiError {
public:
  explicit ResourceExhaustedError(const std::string& message,
                                  std::string code = "resource_exhausted")
    : ApiError(ErrorKind::RESOURCE_EXHAUSTED, std::move(code), message) {}
};

// An unclassified failure's client-facing info.  Its text does not reach the
// client: exception text from the standard library, the filesystem, and third
// party code can name paths, hosts, and internals.  The client gets the kind,
// the code, and a reference; the full text is logged under the same reference
// so an operator can find it.  keepDetail passes the text through; it is set
// only for request-validation exceptions caught while parsing a request (see
// classifyException), whose text describes the request.
ErrorInfo unclassifiedError(ErrorKind fallback, std::string_view code, std::string_view detail,
                            bool keepDetail = false);

// Whether `e` reports an operating-system or library error (std::system_error,
// including filesystem_error, or boost::system::system_error), whose text
// names paths, addresses, or errno detail.
bool reportsSystemError(const std::exception& e);

// An ApiError yields its own classification; anything else takes the caller's
// phase fallback (request parsing: INVALID_REQUEST; execution: INTERNAL) and
// `code` - by default the kind's name, the honest answer for an unclassified
// failure.
//
// Text survives only in the request-parsing phase (the INVALID_REQUEST
// fallback), where request validation throws plain std::runtime_error and
// std::logic_error with messages written for the client, and nothing reads
// storage.  Even there, an exception that reports an operating-system error
// (std::system_error and so std::filesystem::filesystem_error, Boost's
// system_error) is redacted.  Every unclassified failure past parsing is
// redacted, and so is the text of an ApiError marked `redact` (an I/O failure
// names the file's path): its kind and code survive.  An allocation failure in
// any phase is resource_exhausted, never blamed on the request's syntax.
inline ErrorInfo classifyException(const std::exception& e, ErrorKind fallback,
                                   std::string_view code = {}) {
  if (const auto* api = dynamic_cast<const ApiError*>(&e)) {
    if (api->redact) return unclassifiedError(api->kind, api->code, api->what());
    return api->info();
  }
  if (dynamic_cast<const std::bad_alloc*>(&e))
    return ErrorInfo::of(ErrorKind::RESOURCE_EXHAUSTED, "memory allocation failed");
  if (code.empty()) code = errorKindName(fallback);
  bool requestText = fallback == ErrorKind::INVALID_REQUEST &&
                     (dynamic_cast<const std::runtime_error*>(&e) != nullptr ||
                      dynamic_cast<const std::logic_error*>(&e) != nullptr) &&
                     !reportsSystemError(e);
  return unclassifiedError(fallback, code, e.what(), requestText);
}

// classifyException for the in-flight exception inside a catch(...) block.
inline ErrorInfo currentExceptionInfo(ErrorKind fallback, std::string_view code = {}) {
  try {
    throw;
  } catch (const std::exception& e) {
    return classifyException(e, fallback, code);
  } catch (...) {
    if (code.empty()) code = errorKindName(fallback);
    return unclassifiedError(fallback, code, "unknown non-standard exception");
  }
}

// The in-flight exception's own classification and text, unredacted, for code
// that wraps it in another exception. The wrapper decides what clients see.
inline ErrorInfo rawExceptionInfo(ErrorKind fallback) {
  try {
    throw;
  } catch (const ApiError& e) {
    return e.info();
  } catch (const std::exception& e) {
    return {fallback, std::string(errorKindName(fallback)), e.what()};
  } catch (...) {
    return {fallback, std::string(errorKindName(fallback)), "unknown non-standard exception"};
  }
}

}  // namespace luxir
