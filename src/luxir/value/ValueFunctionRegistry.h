// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <ranges>
#include <optional>
#include <string>
#include <string_view>

#include "luxir/value/ValueTypes.h"

namespace luxir {

class BoundValueProgram;
class PluginValueFunction;
struct BucketScalar;
struct ValueNode;
namespace api { struct Val; }

enum class ValueOpcode : uint8_t {
  NONE,
  DEF,
  ADD,
  SUB,
  MUL,
  DIV,
  NEG,
  ABS,
  SQRT,
  LOG,
  LOG1P,
  MIN,
  MAX,
  AVG,
  LT,
  LE,
  GT,
  GE,
  EQ,
  NE,
  AND,
  OR,
  NOT,
  IF,
  RANDOM,
  GEO_DISTANCE,
  DECAY,
};

// Decays take a value, origin, scale, offset, decay, and the score of a missing value.
inline constexpr size_t VALUE_MAX_ARITY = 6;

struct ValueFunction {
  enum class DateUnit : uint8_t { UNSET, SHARED, RAW };
  // ANY also takes GEO_POINT values and non-numeric (STRING or ID) columns.
  // DATE takes only DATE values (either unit).
  enum class Kind : uint8_t { NUMERIC, GEO_POINT, DATE, ANY };
  struct Operand {
    DateUnit unit = DateUnit::UNSET;
    bool lazy = false;
    bool constant = false;
    Kind kind = Kind::NUMERIC;
  };

  using Prepare = void (*)(ValueNode& node, std::span<const ValueNode* const> args);
  using Resolve = ResolvedValue (*)(std::span<const ResolvedValue> args);
  using EvalPoint = ValueResult (*)(BoundValueProgram& program, const ValueNode& node,
                                    int32_t docid, float score);
  using EvalBatch = void (*)(BoundValueProgram& program, const ValueNode& node,
                             std::span<const int32_t> docids,
                             std::span<const float> scores,
                             std::span<ValueResult> results);
  using BoundsPropagate = ValueBounds (*)(const ValueNode& node,
                                          std::span<const ValueBounds> args);
  using EvalElement = ValueResult (*)(BoundValueProgram& program, const ValueNode& node,
                                      const ValueArrayRef& array, int64_t index);
  using EvalBucketScalar = BucketScalar (*)(
      std::span<const BucketScalar> args, ValueType type,
      ValueNature nature);

  ValueOpcode opcode = ValueOpcode::NONE;
  std::string_view name;
  Resolve resolve = nullptr;
  EvalPoint evalPoint = nullptr;
  EvalBatch evalBatch = nullptr;
  BoundsPropagate boundsPropagate = nullptr;
  EvalElement evalElement = nullptr;
  uint8_t minArity = 0;
  uint8_t maxArity = 0;
  std::array<Operand, VALUE_MAX_ARITY> operands{};
  EvalBucketScalar evalBucketScalar = nullptr;
  Prepare prepare = nullptr;
  NaturePolicy natures = NaturePolicy::NUMBER;
  uint8_t natureStart = 0;
  bool pure = true;
  // Optional field-path component on the type declared by operand zero.
  std::string_view component = {};
  // A plugin function's row (PluginValueFunctionRegistry); null for the
  // language's own functions.
  const PluginValueFunction* plugin = nullptr;

  std::array<bool, VALUE_MAX_ARITY> natureConversions(std::span<const ResolvedValue> args) const {
    std::array<bool, VALUE_MAX_ARITY> convert{};
    for (size_t i = 0; i < args.size(); i++) {
      convert[i] = operands[i].kind != Kind::ANY && convertValueNature(natures, args, i, natureStart);
    }
    return convert;
  }

  // Strict failures propagate before the bucket kernel selects lazy operands.
  BucketScalar bucket(std::span<const BucketScalar> args, ValueType type, ValueNature nature) const;

  ResolvedValue resolveOperands(std::span<const ResolvedValue> args) const;

  // Strict INVALID operands make the result INVALID; only lazy operands reach
  // boundsPropagate possibly INVALID.
  ValueBounds bounds(const ValueNode& node, std::span<const ValueBounds> args) const;

  // Shared DATE operands use ns when any of them uses ns. RAW operands keep
  // their native numeric representation.
  std::array<bool, VALUE_MAX_ARITY> dateConversionOperands(
      std::span<const ResolvedValue> args) const {
    bool nanos = false;
    for (size_t i = 0; i < args.size(); i++) {
      if (operands[i].unit == DateUnit::SHARED
          && args[i].nature == ValueNature::DATE_NS) nanos = true;
    }
    std::array<bool, VALUE_MAX_ARITY> convert{};
    for (size_t i = 0; i < args.size(); i++) {
      convert[i] = nanos && operands[i].unit == DateUnit::SHARED
          && args[i].nature == ValueNature::DATE_MS;
    }
    return convert;
  }
};

class ValueFunctionRegistry {
public:
  struct DecimalComparison {
    const ValueFunction* function;
    int64_t bound;
  };
  // The language's functions, then the plugins' (PluginValueFunctionRegistry).
  static const ValueFunction* find(std::string_view name);
  // The language's functions only.
  static const ValueFunction* findBuiltin(std::string_view name);
  using Entries = std::ranges::join_view<std::span<const std::span<const ValueFunction>>>;
  static Entries entries();
  static std::string arrayReducerNames();
  static const ValueFunction* findComponent(ValueFunction::Kind kind, std::string_view name);
  static std::string componentNames(ValueFunction::Kind kind);
  static const ValueFunction* decimalDecoder();
  static std::optional<DecimalComparison> decimalComparison(const ValueFunction* function,
      int scale, const api::Val& literal, bool reverse);
};

// The function families registered beside the core table, each a constant table
// defined in its own translation unit.
std::span<const ValueFunction> valueMathFunctions();
std::span<const ValueFunction> valueDateFunctions();
std::span<const ValueFunction> valueGeoFunctions();
std::span<const ValueFunction> valueHashFunctions();

} // namespace luxir
