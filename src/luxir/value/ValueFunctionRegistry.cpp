// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/value/ValueExpr.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "luxir/reader/PostingsReader.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/geo.h"
#include "luxir/value/AggregateExpr.h"
#include "luxir/value/PluginValueFunction.h"
#include "luxir/value/ValueFunctionSupport.h"
#include "luxir/util/Decimal.h"
#include "luxir/schema/ValCoerce.h"

namespace luxir {
namespace {

using namespace valuefn;

ValueResult decodeScalarColumnValue(const ValueNode& node, int64_t raw) {
  if (node.columnType == FieldType::FLOAT) {
    double decoded = (double)sortableInt32ToFloat((int32_t)raw);
    return std::isnan(decoded) ? ValueResult::missing(node.type)
                               : ValueResult::floating(decoded);
  }
  if (node.columnType == FieldType::DOUBLE) {
    double decoded = sortableInt64ToDouble(raw);
    return std::isnan(decoded) ? ValueResult::missing(node.type)
                               : ValueResult::floating(decoded);
  }
  return ValueResult::integer(raw);
}

bool sumFunction(const ValueNode& node) {
  return node.kind == ValueNodeKind::FUNCTION && node.opcode == ValueOpcode::NONE
      && node.function != nullptr && node.function->name == "sum";
}

// A one-argument array reducer that a single value reduces to itself (up to
// the sum's finite check and its 0.0 + v).
bool singleValueReducer(const ValueNode& node) {
  if (node.kind != ValueNodeKind::FUNCTION || node.childCount != 1 || valueArray(node.type)) return false;
  return node.opcode == ValueOpcode::MIN || node.opcode == ValueOpcode::MAX
      || node.opcode == ValueOpcode::AVG || sumFunction(node);
}

// The reducer `node` over a document's one column value `raw`, with the same
// arithmetic evalSumPoint and evalReducerPoint apply to a one-element array.
ValueResult reduceSingleValue(const ValueNode& node, const ValueNode& column,
                              int64_t raw, int32_t docid) {
  ValueResult value = decodeScalarColumnValue(column, raw);
  if (!value.valid) return ValueResult::missing(node.type);
  if (node.opcode == ValueOpcode::MIN || node.opcode == ValueOpcode::MAX) {
    return promote(value, node.type);
  }
  if (node.opcode == ValueOpcode::AVG) {
    double sum = 0.0;
    __int128 intSum = 0;
    if (value.type == ValueType::DOUBLE) sum += value.doubleValue;
    else intSum += (__int128)value.intValue;
    double out = sum + (double)intSum;
    if (!std::isfinite(out)) runtimeInvalid(node, docid, "produced NaN or infinity");
    return ValueResult::floating(out);
  }
  if (node.type == ValueType::DOUBLE) {
    double sum = 0.0;
    sum += value.type == ValueType::DOUBLE ? value.doubleValue : (double)value.intValue;
    return std::isfinite(sum) ? ValueResult::floating(sum) : ValueResult::missing(node.type);
  }
  return ValueResult::integer(value.intValue);
}

ResolvedValue unaryDemote(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  return {args[0].type, ValueNature::NUMBER};
}

ValueType binaryNumericType(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (valueArray(args[0].type) && valueArray(args[1].type)) {
    throw std::runtime_error(fmt::format(
        "array-to-array arithmetic is not implicit; reduce one side with {}",
        ValueFunctionRegistry::arrayReducerNames()));
  }
  bool array = valueArray(args[0].type) || valueArray(args[1].type);
  bool floating = valueDouble(args[0].type) || valueDouble(args[1].type);
  if (array) return floating ? ValueType::DOUBLE_ARRAY : ValueType::INT64_ARRAY;
  return floating ? ValueType::DOUBLE : ValueType::INT64;
}

// Parsers normalize date-combining operands to a common unit first.
ValueNature commonDateNature(std::span<const ResolvedValue> args) {
  ValueNature nature = ValueNature::NUMBER;
  for (const ResolvedValue& arg : args) {
    if (!valueDate(arg.nature)) continue;
    assert(!valueDate(nature) || nature == arg.nature);
    nature = arg.nature;
  }
  return nature;
}

ResolvedValue addResolve(std::span<const ResolvedValue> args) {
  ValueType type = binaryNumericType(args);
  ValueNature nature = commonDateNature(args);
  int dates = (int)std::ranges::count_if(args, [](const ResolvedValue& arg) {
    return valueDate(arg.nature);
  });
  if (dates == 2) throw std::runtime_error("cannot add two DATE values");
  return {type, nature};
}

ResolvedValue subResolve(std::span<const ResolvedValue> args) {
  commonDateNature(args);
  ValueType type = binaryNumericType(args);
  if (args[0].nature == ValueNature::NUMBER
      && valueDate(args[1].nature)) {
    throw std::runtime_error("cannot subtract a DATE from a number");
  }
  if (valueDate(args[0].nature)
      && args[1].nature == ValueNature::NUMBER) {
    return {type, args[0].nature};
  }
  return {type, ValueNature::NUMBER};
}

ResolvedValue mulResolve(std::span<const ResolvedValue> args) {
  return {binaryNumericType(args), ValueNature::NUMBER};
}

ResolvedValue divResolve(std::span<const ResolvedValue> args) {
  ValueType type = binaryNumericType(args);
  return {valueArray(type) ? ValueType::DOUBLE_ARRAY : ValueType::DOUBLE,
          ValueNature::NUMBER};
}

ResolvedValue defResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (valueArray(args[0].type) != valueArray(args[1].type)) {
    throw std::runtime_error("both arguments must be scalars or both must be arrays");
  }
  bool floating = valueDouble(args[0].type) || valueDouble(args[1].type);
  ValueType type = valueArray(args[0].type)
      ? (floating ? ValueType::DOUBLE_ARRAY : ValueType::INT64_ARRAY)
      : (floating ? ValueType::DOUBLE : ValueType::INT64);
  ValueNature nature = args[0].nature == args[1].nature ? args[0].nature : commonDateNature(args);
  return {type, nature};
}

ResolvedValue minMaxResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  commonDateNature(args);
  if (args.size() == 1) {
    if (!valueArray(args[0].type)) {
      throw std::runtime_error("the one-argument form requires an array");
    }
    return {valueScalarType(args[0].type), args[0].nature};
  }
  if (args[0].nature != args[1].nature) {
    throw std::runtime_error(
        "cannot compare a DATE and a number with min() or max()");
  }
  return {binaryNumericType(args), args[0].nature};
}

ResolvedValue avgResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (!valueArray(args[0].type)) {
    throw std::runtime_error("avg() requires a numeric array");
  }
  return {ValueType::DOUBLE, args[0].nature};
}

ResolvedValue sumResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (!valueArray(args[0].type)) {
    throw std::runtime_error("sum() requires a numeric array");
  }
  if (valueDate(args[0].nature)) {
    throw std::runtime_error("sum() cannot reduce a DATE array");
  }
  return {valueScalarType(args[0].type), args[0].nature};
}

ResolvedValue medianResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (!valueArray(args[0].type)) {
    throw std::runtime_error("median() requires a numeric array");
  }
  return {ValueType::DOUBLE, args[0].nature};
}

// count() takes any value (an ANY operand): it counts a STRING or ID
// column's values from the column's shape, and a GEO_POINT's points.
ResolvedValue countResolve(std::span<const ResolvedValue> args) {
  unused(args);
  return {ValueType::INT64, ValueNature::NUMBER};
}

// Comparisons and logical operators produce 0 or 1.
ResolvedValue truthResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  requireScalars(args);
  return {ValueType::INT64, ValueNature::NUMBER};
}

ResolvedValue ifResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  requireScalars(args);
  if (args[1].nature != args[2].nature) {
    throw std::runtime_error(
        "both branches must be DATE values or both must be numbers");
  }
  bool floating = valueDouble(args[1].type) || valueDouble(args[2].type);
  return {floating ? ValueType::DOUBLE : ValueType::INT64,
          args[1].nature};
}

ResolvedValue randomResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  if (args.size() == 1) {
    throw std::runtime_error(
        "a seed requires a scalar numeric column key; docids are not stable across merges");
  }
  return {ValueType::DOUBLE, ValueNature::NUMBER};
}

void prepareRandom(ValueNode& node, std::span<const ValueNode* const> args) {
  if (args.empty()) {
    node.intValue = (int64_t)(((uint64_t)std::random_device{}() << 32) | std::random_device{}());
    return;
  }
  if (args[0]->type != ValueType::INT64) {
    throw std::runtime_error("seed must be an integer constant expression");
  }
  if (args[1]->kind != ValueNodeKind::COLUMN || valueArray(args[1]->type)) {
    throw std::runtime_error("key must be a scalar numeric column");
  }
  node.intValue = args[0]->intValue;
}

ResolvedValue geoDistanceResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args.subspan(1));
  return {valueArray(args[0].type) ? ValueType::DOUBLE_ARRAY : ValueType::DOUBLE,
          ValueNature::NUMBER};
}

enum class ScalarKernelFailure : uint8_t {
  NONE,
  INTEGER_OVERFLOW,
  NON_FINITE,
};

template <class Int>
struct ScalarKernelValue {
  bool valid = false;
  bool floating = false;
  ScalarKernelFailure failure = ScalarKernelFailure::NONE;
  Int intValue = 0;
  double doubleValue = 0.0;
};

template <class Int>
ScalarKernelValue<Int> integerKernelValue(Int value) {
  ScalarKernelValue<Int> result;
  result.valid = true;
  result.intValue = value;
  return result;
}

template <class Int>
ScalarKernelValue<Int> floatingKernelValue(double value) {
  ScalarKernelValue<Int> result;
  result.valid = true;
  result.floating = true;
  result.doubleValue = value;
  return result;
}

template <class Int>
ScalarKernelValue<Int> failedKernelValue(ScalarKernelFailure failure,
                                         bool floating) {
  ScalarKernelValue<Int> result;
  result.floating = floating;
  result.failure = failure;
  return result;
}

template <class Int>
double kernelDouble(const ScalarKernelValue<Int>& value) {
  return value.floating ? value.doubleValue : (double)value.intValue;
}

template <class Int>
bool kernelTruthy(const ScalarKernelValue<Int>& value) {
  return value.floating ? value.doubleValue != 0.0 : value.intValue != 0;
}

bool comparisonOpcode(ValueOpcode opcode) {
  return opcode == ValueOpcode::LT || opcode == ValueOpcode::LE
      || opcode == ValueOpcode::GT || opcode == ValueOpcode::GE
      || opcode == ValueOpcode::EQ || opcode == ValueOpcode::NE;
}

template <class T>
bool compareValues(ValueOpcode opcode, T a, T b) {
  switch (opcode) {
    case ValueOpcode::LT: return a < b;
    case ValueOpcode::LE: return a <= b;
    case ValueOpcode::GT: return a > b;
    case ValueOpcode::GE: return a >= b;
    case ValueOpcode::EQ: return a == b;
    case ValueOpcode::NE: return a != b;
    case ValueOpcode::NONE:
    case ValueOpcode::DEF:
    case ValueOpcode::ADD:
    case ValueOpcode::SUB:
    case ValueOpcode::MUL:
    case ValueOpcode::DIV:
    case ValueOpcode::NEG:
    case ValueOpcode::ABS:
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P:
    case ValueOpcode::MIN:
    case ValueOpcode::MAX:
    case ValueOpcode::AVG:
    case ValueOpcode::AND:
    case ValueOpcode::OR:
    case ValueOpcode::NOT:
    case ValueOpcode::IF:
    case ValueOpcode::RANDOM:
    case ValueOpcode::DECAY:
    case ValueOpcode::GEO_DISTANCE:
      throw std::logic_error("invalid comparison ValueExpr opcode");
  }
  std::unreachable();
}

template <class Int>
ScalarKernelValue<Int> evalUnaryKernel(
    ValueOpcode opcode, const ScalarKernelValue<Int>& input,
    bool outputDouble) {
  if (!input.valid) return {};
  if (opcode == ValueOpcode::NOT) {
    return integerKernelValue<Int>(kernelTruthy(input) ? 0 : 1);
  }
  if (outputDouble) {
    double value = kernelDouble(input);
    double output = 0.0;
    switch (opcode) {
      case ValueOpcode::NEG: output = -value; break;
      case ValueOpcode::ABS: output = std::abs(value); break;
      case ValueOpcode::SQRT:
      case ValueOpcode::LOG:
      case ValueOpcode::LOG1P:
      case ValueOpcode::NONE:
      case ValueOpcode::DEF:
      case ValueOpcode::ADD:
      case ValueOpcode::SUB:
      case ValueOpcode::MUL:
      case ValueOpcode::DIV:
      case ValueOpcode::MIN:
      case ValueOpcode::MAX:
      case ValueOpcode::AVG:
      case ValueOpcode::LT:
      case ValueOpcode::LE:
      case ValueOpcode::GT:
      case ValueOpcode::GE:
      case ValueOpcode::EQ:
      case ValueOpcode::NE:
      case ValueOpcode::AND:
      case ValueOpcode::OR:
      case ValueOpcode::NOT:
      case ValueOpcode::IF:
      case ValueOpcode::RANDOM:
      case ValueOpcode::DECAY:
      case ValueOpcode::GEO_DISTANCE:
        throw std::logic_error("invalid unary ValueExpr opcode");
    }
    if (!std::isfinite(output)
        && opcode != ValueOpcode::MIN && opcode != ValueOpcode::MAX) {
      return failedKernelValue<Int>(ScalarKernelFailure::NON_FINITE, true);
    }
    return floatingKernelValue<Int>(output);
  }

  Int output = 0;
  bool overflow = false;
  switch (opcode) {
    case ValueOpcode::NEG:
      overflow = __builtin_sub_overflow((Int)0, input.intValue, &output);
      break;
    case ValueOpcode::ABS:
      if (input.intValue >= 0) return integerKernelValue(input.intValue);
      overflow = __builtin_sub_overflow((Int)0, input.intValue, &output);
      break;
    case ValueOpcode::NONE:
    case ValueOpcode::DEF:
    case ValueOpcode::ADD:
    case ValueOpcode::SUB:
    case ValueOpcode::MUL:
    case ValueOpcode::DIV:
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P:
    case ValueOpcode::MIN:
    case ValueOpcode::MAX:
    case ValueOpcode::AVG:
    case ValueOpcode::LT:
    case ValueOpcode::LE:
    case ValueOpcode::GT:
    case ValueOpcode::GE:
    case ValueOpcode::EQ:
    case ValueOpcode::NE:
    case ValueOpcode::AND:
    case ValueOpcode::OR:
    case ValueOpcode::NOT:
    case ValueOpcode::IF:
    case ValueOpcode::RANDOM:
    case ValueOpcode::DECAY:
    case ValueOpcode::GEO_DISTANCE:
      throw std::logic_error("invalid integer unary ValueExpr opcode");
  }
  return overflow
      ? failedKernelValue<Int>(ScalarKernelFailure::INTEGER_OVERFLOW, false)
      : integerKernelValue(output);
}

template <class Int>
ScalarKernelValue<Int> evalBinaryKernel(
    ValueOpcode opcode, const ScalarKernelValue<Int>& left,
    const ScalarKernelValue<Int>& right, bool outputDouble) {
  if (opcode == ValueOpcode::AND || opcode == ValueOpcode::OR) {
    if (!left.valid) return {};
    bool leftTrue = kernelTruthy(left);
    if (opcode == ValueOpcode::AND && !leftTrue) return integerKernelValue<Int>(0);
    if (opcode == ValueOpcode::OR && leftTrue) return integerKernelValue<Int>(1);
    if (!right.valid) return {};
    return integerKernelValue<Int>(kernelTruthy(right) ? 1 : 0);
  }
  if (!left.valid || !right.valid) return {};
  if (comparisonOpcode(opcode)) {
    bool result = left.floating || right.floating
        ? compareValues(opcode, kernelDouble(left), kernelDouble(right))
        : compareValues(opcode, left.intValue, right.intValue);
    return integerKernelValue<Int>(result ? 1 : 0);
  }
  if (outputDouble) {
    double a = kernelDouble(left);
    double b = kernelDouble(right);
    if (opcode == ValueOpcode::DIV && b == 0.0) return {};
    double output = 0.0;
    switch (opcode) {
      case ValueOpcode::ADD: output = a + b; break;
      case ValueOpcode::SUB: output = a - b; break;
      case ValueOpcode::MUL: output = a * b; break;
      case ValueOpcode::DIV: output = a / b; break;
      case ValueOpcode::MIN: output = std::min(a, b); break;
      case ValueOpcode::MAX: output = std::max(a, b); break;
      case ValueOpcode::NONE:
      case ValueOpcode::DEF:
      case ValueOpcode::NEG:
      case ValueOpcode::ABS:
      case ValueOpcode::SQRT:
      case ValueOpcode::LOG:
      case ValueOpcode::LOG1P:
      case ValueOpcode::AVG:
      case ValueOpcode::LT:
      case ValueOpcode::LE:
      case ValueOpcode::GT:
      case ValueOpcode::GE:
      case ValueOpcode::EQ:
      case ValueOpcode::NE:
      case ValueOpcode::AND:
      case ValueOpcode::OR:
      case ValueOpcode::NOT:
      case ValueOpcode::IF:
      case ValueOpcode::RANDOM:
      case ValueOpcode::DECAY:
      case ValueOpcode::GEO_DISTANCE:
        throw std::logic_error("invalid binary ValueExpr opcode");
    }
    if (!std::isfinite(output)
        && opcode != ValueOpcode::MIN && opcode != ValueOpcode::MAX) {
      return failedKernelValue<Int>(ScalarKernelFailure::NON_FINITE, true);
    }
    return floatingKernelValue<Int>(output);
  }

  Int output = 0;
  bool overflow = false;
  switch (opcode) {
    case ValueOpcode::ADD:
      overflow = __builtin_add_overflow(left.intValue, right.intValue,
                                        &output);
      break;
    case ValueOpcode::SUB:
      overflow = __builtin_sub_overflow(left.intValue, right.intValue,
                                        &output);
      break;
    case ValueOpcode::MUL:
      overflow = __builtin_mul_overflow(left.intValue, right.intValue,
                                        &output);
      break;
    case ValueOpcode::MIN:
      output = std::min(left.intValue, right.intValue);
      break;
    case ValueOpcode::MAX:
      output = std::max(left.intValue, right.intValue);
      break;
    case ValueOpcode::NONE:
    case ValueOpcode::DEF:
    case ValueOpcode::DIV:
    case ValueOpcode::NEG:
    case ValueOpcode::ABS:
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P:
    case ValueOpcode::AVG:
    case ValueOpcode::LT:
    case ValueOpcode::LE:
    case ValueOpcode::GT:
    case ValueOpcode::GE:
    case ValueOpcode::EQ:
    case ValueOpcode::NE:
    case ValueOpcode::AND:
    case ValueOpcode::OR:
    case ValueOpcode::NOT:
    case ValueOpcode::IF:
    case ValueOpcode::RANDOM:
    case ValueOpcode::DECAY:
    case ValueOpcode::GEO_DISTANCE:
      throw std::logic_error("invalid integer binary ValueExpr opcode");
  }
  return overflow
      ? failedKernelValue<Int>(ScalarKernelFailure::INTEGER_OVERFLOW, false)
      : integerKernelValue(output);
}

ScalarKernelValue<int64_t> kernelValue(const ValueResult& value) {
  if (!value.valid) return {};
  return value.type == ValueType::DOUBLE
      ? floatingKernelValue<int64_t>(value.doubleValue)
      : integerKernelValue<int64_t>(value.intValue);
}

ValueResult evalBinaryScalar(const ValueNode& node, const ValueResult& left, const ValueResult& right,
                             int32_t docid) {
  ScalarKernelValue<int64_t> result = evalBinaryKernel(
      node.opcode, kernelValue(left), kernelValue(right),
      node.type == ValueType::DOUBLE);
  if (result.failure == ScalarKernelFailure::INTEGER_OVERFLOW) {
    runtimeInvalid(node, docid, "overflowed int64");
  }
  if (result.failure == ScalarKernelFailure::NON_FINITE) {
    runtimeInvalid(node, docid, "produced NaN or infinity");
  }
  if (!result.valid) return ValueResult::missing(node.type);
  return result.floating ? ValueResult::floating(result.doubleValue)
                         : ValueResult::integer(result.intValue);
}

ValueResult evalUnaryScalar(const ValueNode& node, const ValueResult& input,
                            int32_t docid) {
  ScalarKernelValue<int64_t> result = evalUnaryKernel(
      node.opcode, kernelValue(input), node.type == ValueType::DOUBLE);
  if (result.failure == ScalarKernelFailure::INTEGER_OVERFLOW) {
    runtimeInvalid(node, docid, "overflowed int64");
  }
  if (result.failure == ScalarKernelFailure::NON_FINITE) {
    runtimeInvalid(node, docid, "produced NaN or infinity");
  }
  if (!result.valid) return ValueResult::missing(node.type);
  return result.floating ? ValueResult::floating(result.doubleValue)
                         : ValueResult::integer(result.intValue);
}

ScalarKernelValue<__int128> kernelValue(const BucketScalar& value) {
  if (!value.valid) return {};
  return value.type == BucketValueType::DOUBLE
      ? floatingKernelValue<__int128>(value.doubleValue)
      : integerKernelValue<__int128>(value.intValue);
}

template <ValueOpcode Opcode, size_t Arity>
BucketScalar evalBucketOperation(
    std::span<const BucketScalar> args, ValueType type, ValueNature nature) {
  static_assert(Arity == 1 || Arity == 2);
  assert(args.size() == Arity);
  BucketValueType bucketType = type == ValueType::DOUBLE
      ? BucketValueType::DOUBLE : BucketValueType::INT128;
  if (!args[0].valid) return BucketScalar::missing(bucketType, nature);
  ScalarKernelValue<__int128> result;
  if constexpr (Arity == 1) {
    result = evalUnaryKernel(
        Opcode, kernelValue(args[0]), type == ValueType::DOUBLE);
  } else {
    result = evalBinaryKernel(
        Opcode, kernelValue(args[0]), kernelValue(args[1]),
        type == ValueType::DOUBLE);
  }
  if (result.failure == ScalarKernelFailure::INTEGER_OVERFLOW) {
    return BucketScalar::failed(bucketType, nature,
                                AggregateFailure::INT128_OVERFLOW);
  }
  if (result.failure == ScalarKernelFailure::NON_FINITE) {
    return BucketScalar::failed(bucketType, nature,
                                AggregateFailure::NON_FINITE_EXPRESSION);
  }
  if (!result.valid) {
    for (const BucketScalar& arg : args) {
      if (arg.failure != AggregateFailure::NONE) {
        return BucketScalar::failed(bucketType, nature, arg.failure);
      }
    }
    return BucketScalar::missing(bucketType, nature);
  }
  return result.floating ? BucketScalar::floating(result.doubleValue, nature)
                         : BucketScalar::integer(result.intValue, nature);
}

BucketScalar evalIfBucket(std::span<const BucketScalar> args, ValueType type, ValueNature nature) {
  BucketValueType bucketType = type == ValueType::DOUBLE
      ? BucketValueType::DOUBLE : BucketValueType::INT128;
  if (!args[0].valid) return BucketScalar::missing(bucketType, nature);
  const BucketScalar& selected = args[kernelTruthy(kernelValue(args[0])) ? 1 : 2];
  if (selected.failure != AggregateFailure::NONE) {
    return BucketScalar::failed(bucketType, nature, selected.failure);
  }
  if (!selected.valid) return BucketScalar::missing(bucketType, nature);
  if (type == ValueType::DOUBLE) {
    return BucketScalar::floating(kernelDouble(kernelValue(selected)), nature);
  }
  return BucketScalar::integer(selected.intValue, nature);
}

bool unaryOpcode(ValueOpcode opcode) {
  return opcode == ValueOpcode::NEG || opcode == ValueOpcode::ABS || opcode == ValueOpcode::NOT;
}

bool reducerOpcode(ValueOpcode opcode) {
  return opcode == ValueOpcode::MIN || opcode == ValueOpcode::MAX
      || opcode == ValueOpcode::AVG;
}

ValueResult evalSumPoint(BoundValueProgram& program, const ValueNode& node,
                         int32_t docid, float score) {
  // Parse-time constant analysis binds no nodes.
  uint32_t index = nodeIndex(program, node);
  if (index < program.nodes.size() && program.nodes[index].singleValueColumn != UINT32_MAX) {
    return program.evalSingleValue(index, docid, score, false);
  }
  ValueResult input = program.evalNode(node.children[0], docid, score);
  if (!input.valid || input.array.size == 0) {
    return ValueResult::missing(node.type);
  }
  __int128 intSum = 0;
  double doubleSum = 0.0;
  int64_t present = 0;
  for (int64_t i = 0; i < input.array.size; i++) {
    ValueResult value = program.evalArrayElement(input.array, i);
    if (!value.valid) continue;
    if (node.type == ValueType::DOUBLE) {
      doubleSum += value.type == ValueType::DOUBLE ? value.doubleValue : (double)value.intValue;
    } else {
      intSum += (__int128)value.intValue;
    }
    present++;
  }
  if (present == 0) return ValueResult::missing(node.type);
  if (node.type == ValueType::DOUBLE) {
    return std::isfinite(doubleSum) ? ValueResult::floating(doubleSum)
                                    : ValueResult::missing(node.type);
  }
  if (intSum < INT64_MIN || intSum > INT64_MAX) return ValueResult::missing(node.type);
  return ValueResult::integer((int64_t)intSum);
}

// The middle present value, or the mean of the two middle values for an
// even count (Elasticsearch's median sort mode).
ValueResult evalMedianPoint(BoundValueProgram& program, const ValueNode& node,
                            int32_t docid, float score) {
  ValueResult input = program.evalNode(node.children[0], docid, score);
  if (!input.valid || input.array.size == 0) {
    return ValueResult::missing(node.type);
  }
  thread_local std::vector<double> values;
  values.clear();
  for (int64_t i = 0; i < input.array.size; i++) {
    ValueResult value = program.evalArrayElement(input.array, i);
    if (!value.valid) continue;
    double number = value.type == ValueType::DOUBLE ? value.doubleValue
                                                    : (double)value.intValue;
    // Like avg(), a NaN or infinite input fails the document whichever
    // position it would take.
    if (!std::isfinite(number)) runtimeInvalid(node, docid, "produced NaN or infinity");
    values.push_back(number);
  }
  if (values.empty()) return ValueResult::missing(node.type);
  size_t mid = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + (ptrdiff_t)mid, values.end());
  double upper = values[mid];
  if (values.size() % 2 == 1) return ValueResult::floating(upper);
  double lower = *std::max_element(values.begin(), values.begin() + (ptrdiff_t)mid);
  double out = lower + (upper - lower) / 2;
  if (!std::isfinite(out)) runtimeInvalid(node, docid, "produced NaN or infinity");
  return ValueResult::floating(out);
}

ValueResult evalCountPoint(BoundValueProgram& program, const ValueNode& node,
                           int32_t docid, float score) {
  if (program.program.nodes[node.children[0]].type == ValueType::COLUMN_ONLY) {
    BoundStringColumn* column = program.nodes[node.children[0]].stringColumn;
    if (program.nodes[node.children[0]].mapping) {
      auto value = program.evalColumn(node.children[0], docid, score);
      return ValueResult::integer(value.valid ? value.array.size : 0);
    }
    if (column == nullptr || !column->cursor.seek(docid)) return ValueResult::integer(0);
    return ValueResult::integer(column->cursor.count());
  }
  // A scalar column whose stored values are all values (no NaN) counts
  // its presence; its value is never decoded.
  const ValueNode& child = program.program.nodes[node.children[0]];
  const BoundValueNode& boundChild = program.nodes[node.children[0]];
  if (child.kind == ValueNodeKind::COLUMN && !valueArray(child.type)
      && boundChild.storedAreValues && !boundChild.mapping) {
    return ValueResult::integer(program.columnHasValue(node.children[0], docid) ? 1 : 0);
  }
  ValueResult input = program.evalNode(node.children[0], docid, score);
  if (!input.valid) return ValueResult::integer(0);
  if (!valueArray(input.type)) return ValueResult::integer(1);
  int64_t present = 0;
  for (int64_t i = 0; i < input.array.size; i++) {
    if (program.evalArrayElement(input.array, i).valid) present++;
  }
  return ValueResult::integer(present);
}

ValueResult invalidReducerElement(
    BoundValueProgram& program, const ValueNode& node,
    const ValueArrayRef& array, int64_t index) {
  unused(program);
  unused(node);
  unused(array);
  unused(index);
  throw std::logic_error("scalar reducer used as an array expression");
}

ValueResult evalSumElement(BoundValueProgram& program, const ValueNode& node,
                           const ValueArrayRef& array, int64_t index) {
  return invalidReducerElement(program, node, array, index);
}

ValueResult evalMedianElement(BoundValueProgram& program, const ValueNode& node,
                              const ValueArrayRef& array, int64_t index) {
  return invalidReducerElement(program, node, array, index);
}

ValueResult evalCountElement(BoundValueProgram& program, const ValueNode& node,
                             const ValueArrayRef& array, int64_t index) {
  return invalidReducerElement(program, node, array, index);
}

ValueResult evalDefPoint(BoundValueProgram& program, const ValueNode& node,
                         int32_t docid, float score) {
  ValueResult first = program.evalNode(node.children[0], docid, score);
  ValueResult selected = first.valid ? first : program.evalNode(node.children[1], docid, score);
  if (selected.valid && valueArray(node.type)) {
    return ValueResult::arrayValue(
        node.type, (uint32_t)(&node - program.program.nodes.data()), docid, score,
        selected.array.size);
  }
  return promote(selected, node.type);
}

ValueResult evalUnaryPoint(BoundValueProgram& program, const ValueNode& node,
                           int32_t docid, float score) {
  ValueResult first = program.evalNode(node.children[0], docid, score);
  if (!first.valid) return ValueResult::missing(node.type);
  if (valueArray(first.type)) {
    return ValueResult::arrayValue(node.type, (uint32_t)(&node - program.program.nodes.data()),
                                   docid, score, first.array.size);
  }
  return evalUnaryScalar(node, first, docid);
}

ValueResult evalBinaryPoint(BoundValueProgram& program, const ValueNode& node,
                            int32_t docid, float score) {
  ValueResult first = program.evalNode(node.children[0], docid, score);
  ValueResult second = program.evalNode(node.children[1], docid, score);
  if (valueArray(node.type)) {
    if (!first.valid || !second.valid) return ValueResult::missing(node.type);
    int64_t size = valueArray(first.type) ? first.array.size : second.array.size;
    return ValueResult::arrayValue(node.type, (uint32_t)(&node - program.program.nodes.data()),
                                   docid, score, size);
  }
  return evalBinaryScalar(node, first, second, docid);
}

ValueResult evalReducerPoint(BoundValueProgram& program, const ValueNode& node,
                             int32_t docid, float score) {
  // Parse-time constant analysis binds no nodes.
  uint32_t index = nodeIndex(program, node);
  if (index < program.nodes.size() && program.nodes[index].singleValueColumn != UINT32_MAX) {
    return program.evalSingleValue(index, docid, score, false);
  }
  ValueResult first = program.evalNode(node.children[0], docid, score);
  if (!first.valid || first.array.size == 0) return ValueResult::missing(node.type);
  if (node.opcode != ValueOpcode::AVG
      && program.program.nodes[first.array.node].kind == ValueNodeKind::COLUMN
      && !program.program.nodes[first.array.node].source
      && program.nodes[first.array.node].column->multiSet()) {
    // A set column holds the doc's values ascending, so min is the
    // first present element and max the last (a NaN reads as missing).
    bool fromEnd = node.opcode == ValueOpcode::MAX;
    for (int64_t i = 0; i < first.array.size; i++) {
      ValueResult next = program.evalArrayElement(
          first.array, fromEnd ? first.array.size - 1 - i : i);
      if (next.valid) return promote(next, node.type);
    }
    return ValueResult::missing(node.type);
  }
  if (node.opcode != ValueOpcode::AVG && node.type == ValueType::INT64
      && program.program.nodes[first.array.node].kind == ValueNodeKind::COLUMN) {
    auto& bound = program.nodes[first.array.node];
    bool maximum = node.opcode == ValueOpcode::MAX;
    int64_t raw = first.array.size >= NumColumnFormat::BULK_SIZE
        ? bound.column->selectedRangeValue(bound.valueStart, bound.valueEnd, maximum, bound.bulkIterator->values())
        : bound.column->selectedRangeValue(bound.valueStart, bound.valueEnd, maximum, bound.iterator->values());
    return ValueResult::integer(raw);
  }
  ValueResult aggregate = ValueResult::missing(valueScalarType(first.type));
  double sum = 0.0;
  __int128 intSum = 0;
  int64_t present = 0;
  for (int64_t i = 0; i < first.array.size; i++) {
    ValueResult next = program.evalArrayElement(first.array, i);
    if (!next.valid) continue;
    if (node.opcode == ValueOpcode::AVG) {
      if (next.type == ValueType::DOUBLE) sum += next.doubleValue;
      else intSum += (__int128)next.intValue;
    } else if (!aggregate.valid) {
      aggregate = next;
    } else if (node.type == ValueType::DOUBLE) {
      double a = aggregate.type == ValueType::DOUBLE ? aggregate.doubleValue
                                                    : (double)aggregate.intValue;
      double b = next.type == ValueType::DOUBLE ? next.doubleValue : (double)next.intValue;
      aggregate = ValueResult::floating(
          node.opcode == ValueOpcode::MIN ? std::min(a, b) : std::max(a, b));
    } else {
      aggregate.intValue = node.opcode == ValueOpcode::MIN
          ? std::min(aggregate.intValue, next.intValue)
          : std::max(aggregate.intValue, next.intValue);
    }
    present++;
  }
  if (present == 0) return ValueResult::missing(node.type);
  if (node.opcode == ValueOpcode::AVG) {
    double out = (sum + (double)intSum) / (double)present;
    if (!std::isfinite(out)) runtimeInvalid(node, docid, "produced NaN or infinity");
    return ValueResult::floating(out);
  }
  return promote(aggregate, node.type);
}

ValueResult evalMinMaxPoint(BoundValueProgram& program, const ValueNode& node,
                            int32_t docid, float score) {
  return node.childCount == 1 ? evalReducerPoint(program, node, docid, score)
                             : evalBinaryPoint(program, node, docid, score);
}

bool truthyResult(const ValueResult& value) {
  return value.type == ValueType::DOUBLE ? value.doubleValue != 0.0
                                         : value.intValue != 0;
}

// && and || evaluate their right side only when the left does not decide.
ValueResult evalLogicalPoint(BoundValueProgram& program, const ValueNode& node,
                             int32_t docid, float score) {
  ValueResult left = program.evalNode(node.children[0], docid, score);
  if (!left.valid) return ValueResult::missing(node.type);
  bool leftTrue = truthyResult(left);
  if (node.opcode == ValueOpcode::AND && !leftTrue) return ValueResult::integer(0);
  if (node.opcode == ValueOpcode::OR && leftTrue) return ValueResult::integer(1);
  ValueResult right = program.evalNode(node.children[1], docid, score);
  if (!right.valid) return ValueResult::missing(node.type);
  return ValueResult::integer(truthyResult(right) ? 1 : 0);
}

// Only the selected branch is evaluated. A missing condition is missing.
ValueResult evalIfPoint(BoundValueProgram& program, const ValueNode& node,
                        int32_t docid, float score) {
  ValueResult condition = program.evalNode(node.children[0], docid, score);
  if (!condition.valid) return ValueResult::missing(node.type);
  uint32_t branch = node.children[truthyResult(condition) ? 1 : 2];
  return promote(program.evalNode(branch, docid, score), node.type);
}

uint64_t mix64(uint64_t z) {
  z += UINT64_C(0x9e3779b97f4a7c15);
  z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31);
}

// node.intValue holds the seed. Seeded calls hash the column's numeric bits;
// unseeded calls hash the reader-global document number with a fresh seed.
// 24 bits keep the result exact as a float score and below 1.
ValueResult evalRandomPoint(BoundValueProgram& program, const ValueNode& node,
                            int32_t docid, float score) {
  uint64_t key;
  if (node.childCount == 0) {
    key = (uint64_t)(program.segment->base + docid);
  } else {
    ValueResult value = program.evalNode(node.children[1], docid, score);
    if (!value.valid) return ValueResult::missing(node.type);
    // Keys hash by their stored bits, the identity exact queries and facets
    // use: NaN is canonical in the column, and -0.0 differs from 0.0.
    if (program.program.nodes[node.children[1]].columnType == FieldType::FLOAT) {
      key = std::bit_cast<uint32_t>((float)value.doubleValue);
    } else {
      key = value.type == ValueType::DOUBLE ? std::bit_cast<uint64_t>(value.doubleValue)
                                            : (uint64_t)value.intValue;
    }
  }
  uint64_t hash = mix64((uint64_t)node.intValue ^ mix64(key));
  return ValueResult::floating((double)(hash >> 40) * 0x1p-24);
}

void prepareGeoDistance(ValueNode&, std::span<const ValueNode* const> args) {
  geo::checkLatitude(numberOf(*args[1]));
  geo::checkLongitude(numberOf(*args[2]));
}

double geoMetersFrom(const geo::HaversinOrigin& origin, int64_t packed) {
  return geo::haversinMeters(geo::haversinSortKey(
      origin, geo::decodeLatitude(geo::unpackLatitude(packed)),
      geo::decodeLongitude(geo::unpackLongitude(packed))));
}

double geoMeters(BoundValueProgram& program, const ValueNode& node, int64_t packed) {
  const auto& nodes = program.program.nodes;
  return geo::haversinMeters(
      numberOf(nodes[node.children[1]]), numberOf(nodes[node.children[2]]),
      geo::decodeLatitude(geo::unpackLatitude(packed)),
      geo::decodeLongitude(geo::unpackLongitude(packed)));
}

ValueResult evalGeoDistancePoint(BoundValueProgram& program, const ValueNode& node,
                                 int32_t docid, float score) {
  ValueResult point = program.evalNode(node.children[0], docid, score);
  if (!point.valid) return ValueResult::missing(node.type);
  if (valueArray(point.type)) {
    return ValueResult::arrayValue(node.type, (uint32_t)(&node - program.program.nodes.data()),
                                   docid, score, point.array.size);
  }
  return ValueResult::floating(geoMeters(program, node, point.intValue));
}

ValueResult evalGeoDistanceElement(BoundValueProgram& program, const ValueNode& node,
                                   const ValueArrayRef& array, int64_t index) {
  ValueResult points = program.evalNode(node.children[0], array.docid, array.score);
  ValueResult point = program.evalArrayElement(points.array, index);
  if (!point.valid) return ValueResult::missing(ValueType::DOUBLE);
  return ValueResult::floating(geoMeters(program, node, point.intValue));
}

ResolvedValue decayResolve(std::span<const ResolvedValue> args) {
  requireNumeric(args);
  return {ValueType::DOUBLE, ValueNature::NUMBER};
}

enum class DecayShape : uint8_t { GAUSS, EXP, LINEAR };

// A decay node keeps its shape in intValue and its precomputed coefficient
// (1 - decay for linear, ln(decay) otherwise) in doubleValue.
template <DecayShape Shape>
void prepareDecay(ValueNode& node, std::span<const ValueNode* const> args) {
  double origin = numberOf(*args[1]);
  double scale = numberOf(*args[2]);
  double offset = args.size() > 3 ? numberOf(*args[3]) : 0.0;
  double decay = args.size() > 4 ? numberOf(*args[4]) : 0.5;
  if (!std::isfinite(origin)) throw std::runtime_error("origin must be finite");
  if (!(scale > 0.0) || !std::isfinite(scale)) {
    throw std::runtime_error("scale must be positive and finite");
  }
  if (!(offset >= 0.0) || !std::isfinite(offset)) {
    throw std::runtime_error("offset must be non-negative and finite");
  }
  if (!(decay > 0.0 && decay < 1.0)) {
    throw std::runtime_error("decay must be strictly between 0 and 1");
  }
  node.intValue = (int64_t)Shape;
  node.doubleValue = Shape == DecayShape::LINEAR ? 1.0 - decay : std::log(decay);
}

double decayDistance(const ValueResult& value, const ValueResult& origin, double offset) {
  double distance;
  if (value.type == ValueType::INT64 && origin.type == ValueType::INT64) {
    __int128 delta = (__int128)value.intValue - origin.intValue;
    distance = (double)(delta < 0 ? -delta : delta);
  } else {
    double v = value.type == ValueType::DOUBLE ? value.doubleValue : (double)value.intValue;
    double o = origin.type == ValueType::DOUBLE ? origin.doubleValue : (double)origin.intValue;
    distance = std::abs(v - o);
  }
  return std::max(0.0, distance - offset);
}

double decayScore(const ValueNode& node, double distance, double scale) {
  double ratio = distance / scale;
  switch ((DecayShape)node.intValue) {
    case DecayShape::GAUSS: return std::exp(node.doubleValue * (ratio * ratio));
    case DecayShape::EXP: return std::exp(node.doubleValue * ratio);
    case DecayShape::LINEAR: return std::max(0.0, 1.0 - ratio * node.doubleValue);
  }
  std::unreachable();
}

ValueResult evalDecayPoint(BoundValueProgram& program, const ValueNode& node,
                           int32_t docid, float score) {
  const auto& nodes = program.program.nodes;
  const ValueNode& originNode = nodes[node.children[1]];
  ValueResult origin = originNode.type == ValueType::INT64
      ? ValueResult::integer(originNode.intValue) : ValueResult::floating(originNode.doubleValue);
  double scale = numberOf(nodes[node.children[2]]);
  double offset = node.childCount > 3 ? numberOf(nodes[node.children[3]]) : 0.0;
  ValueResult value = program.evalNode(node.children[0], docid, score);
  if (!value.valid) return ValueResult::floating(1.0);
  auto distance = [&](const ValueResult& element) {
    return decayDistance(element, origin, offset);
  };
  double closest = std::numeric_limits<double>::infinity();
  bool present = false;
  if (valueArray(value.type)) {
    for (int64_t i = 0; i < value.array.size; i++) {
      ValueResult element = program.evalArrayElement(value.array, i);
      if (!element.valid || (element.type == ValueType::DOUBLE && std::isnan(element.doubleValue))) continue;
      closest = std::min(closest, distance(element));
      present = true;
    }
  } else if (value.type != ValueType::DOUBLE || !std::isnan(value.doubleValue)) {
    closest = distance(value);
    present = true;
  }
  return ValueResult::floating(present ? decayScore(node, closest, scale) : 1.0);
}

ValueResult evalFunctionElement(BoundValueProgram& program, const ValueNode& node,
                                const ValueArrayRef& array, int64_t index) {
  auto operand = [&](uint32_t child) {
    ValueResult value = program.evalNode(child, array.docid, array.score);
    return valueArray(value.type) ? program.evalArrayElement(value.array, index) : value;
  };
  ValueResult first = operand(node.children[0]);
  if (node.opcode == ValueOpcode::DEF) {
    if (first.valid) return promote(first, valueScalarType(node.type));
    return promote(operand(node.children[1]), valueScalarType(node.type));
  }
  if (unaryOpcode(node.opcode)) {
    ValueNode scalar = node;
    scalar.type = valueScalarType(node.type);
    return evalUnaryScalar(scalar, first, array.docid);
  }
  ValueResult second = operand(node.children[1]);
  ValueNode scalar = node;
  scalar.type = valueScalarType(node.type);
  return evalBinaryScalar(scalar, first, second, array.docid);
}

ValueBounds promoteBounds(ValueBounds bounds, ValueType type) {
  if (valueDouble(type) && !valueDouble(bounds.type)
      && bounded(bounds)) {
    ValueBounds promoted = ValueBounds::floatingRange(
        (double)bounds.intMin, (double)bounds.intMax, bounds.mayBeMissing);
    promoted.type = type;
    promoted.alwaysMissing = bounds.alwaysMissing;
    promoted.minAttained = bounds.minAttained;
    promoted.maxAttained = bounds.maxAttained;
    return promoted;
  }
  return retag(bounds, type);
}

ValueBounds unaryBounds(const ValueNode& node, const ValueBounds& input) {
  if (invalid(input)) return retag(input, node.type);
  if (!bounded(input)) {
    return ValueBounds::unbounded(node.type, input.mayBeMissing, input.alwaysMissing);
  }
  if (input.alwaysMissing) {
    return ValueBounds::unbounded(node.type, true, true);
  }

  double low = boundMinAsDouble(input);
  double high = boundMaxAsDouble(input);
  if ((node.opcode == ValueOpcode::NEG || node.opcode == ValueOpcode::ABS)
      && !valueDouble(node.type)) {
    if (input.intMin == std::numeric_limits<int64_t>::min()) {
      return input.minAttained
          ? ValueBounds::invalid(node.type, BoundsInvalidity::INTEGER_OVERFLOW, input.mayBeMissing)
          : ValueBounds::unbounded(node.type, input.mayBeMissing);
    }
    ValueBounds out;
    if (node.opcode == ValueOpcode::NEG) {
      out = ValueBounds::integerRange(-input.intMax, -input.intMin,
                                 input.mayBeMissing);
    }
    else if (input.intMin >= 0) out = ValueBounds::integerRange(input.intMin, input.intMax,
                                                           input.mayBeMissing);
    else if (input.intMax <= 0) out = ValueBounds::integerRange(-input.intMax, -input.intMin,
                                                           input.mayBeMissing);
    else out = ValueBounds::integerRange(0, std::max(-input.intMin, input.intMax),
                                    input.mayBeMissing);
    out.type = node.type;
    if (node.opcode == ValueOpcode::NEG) {
      out.minAttained = input.maxAttained;
      out.maxAttained = input.minAttained;
    } else if (input.intMin >= 0) {
      out.minAttained = input.minAttained;
      out.maxAttained = input.maxAttained;
    } else if (input.intMax <= 0) {
      out.minAttained = input.maxAttained;
      out.maxAttained = input.minAttained;
    } else {
      out.minAttained = false;
      out.maxAttained = (-input.intMin == out.intMax && input.minAttained)
          || (input.intMax == out.intMax && input.maxAttained);
    }
    return out;
  }

  double outLow = 0.0;
  double outHigh = 0.0;
  switch (node.opcode) {
    case ValueOpcode::NEG:
      outLow = -high;
      outHigh = -low;
      break;
    case ValueOpcode::ABS:
      outLow = low <= 0.0 && high >= 0.0
          ? 0.0 : std::min(std::abs(low), std::abs(high));
      outHigh = std::max(std::abs(low), std::abs(high));
      break;
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P:
    case ValueOpcode::NONE:
    case ValueOpcode::DEF:
    case ValueOpcode::ADD:
    case ValueOpcode::SUB:
    case ValueOpcode::MUL:
    case ValueOpcode::DIV:
    case ValueOpcode::MIN:
    case ValueOpcode::MAX:
    case ValueOpcode::AVG:
    case ValueOpcode::LT:
    case ValueOpcode::LE:
    case ValueOpcode::GT:
    case ValueOpcode::GE:
    case ValueOpcode::EQ:
    case ValueOpcode::NE:
    case ValueOpcode::AND:
    case ValueOpcode::OR:
    case ValueOpcode::NOT:
    case ValueOpcode::IF:
    case ValueOpcode::RANDOM:
    case ValueOpcode::DECAY:
    case ValueOpcode::GEO_DISTANCE:
      throw std::runtime_error("invalid unary ValueExpr opcode");
  }
  if (!std::isfinite(outLow) || !std::isfinite(outHigh)) {
    BoundsInvalidity why = std::isnan(outLow) || std::isnan(outHigh)
        ? BoundsInvalidity::NAN_VALUE
        : outLow < 0.0 ? BoundsInvalidity::NEGATIVE_INFINITY
                       : BoundsInvalidity::POSITIVE_INFINITY;
    if (input.minAttained && input.maxAttained) {
      return ValueBounds::invalid(node.type, why, input.mayBeMissing);
    }
    return ValueBounds::unbounded(node.type, input.mayBeMissing);
  }
  ValueBounds out = ValueBounds::floatingRange(outLow, outHigh, input.mayBeMissing);
  out.type = node.type;
  if (node.opcode == ValueOpcode::NEG) {
    out.minAttained = input.maxAttained;
    out.maxAttained = input.minAttained;
  } else if (node.opcode == ValueOpcode::ABS && high <= 0.0) {
    out.minAttained = input.maxAttained;
    out.maxAttained = input.minAttained;
  } else if (node.opcode == ValueOpcode::ABS && low < 0.0 && high > 0.0) {
    out.minAttained = false;
    out.maxAttained = (std::abs(low) == outHigh && input.minAttained)
        || (std::abs(high) == outHigh && input.maxAttained);
  } else {
    out.minAttained = input.minAttained;
    out.maxAttained = input.maxAttained;
  }
  return out;
}

template <class T, class Eval>
void attainBinaryBounds(ValueBounds& out, const ValueBounds& left, const ValueBounds& right,
                        T amin, T amax, T bmin, T bmax, T low, T high, Eval eval) {
  bool fixed = (amin == amax && !left.mayBeMissing) || (bmin == bmax && !right.mayBeMissing);
  if (!fixed) return;
  std::array<T, 2> a{amin, amax}, b{bmin, bmax};
  std::array<bool, 2> aPresent{left.minAttained, left.maxAttained};
  std::array<bool, 2> bPresent{right.minAttained, right.maxAttained};
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) {
    if (!aPresent[i] || !bPresent[j]) continue;
    auto value = eval(a[i], b[j]);
    out.minAttained = out.minAttained || value == low;
    out.maxAttained = out.maxAttained || value == high;
  }
}

ValueBounds binaryBounds(const ValueNode& node, const ValueBounds& left,
                         const ValueBounds& right) {
  if (invalid(left)) return retag(left, node.type);
  if (invalid(right)) return retag(right, node.type);
  bool mayMissing = left.mayBeMissing || right.mayBeMissing;
  bool alwaysMissing = left.alwaysMissing || right.alwaysMissing;
  if (alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
  if (!bounded(left) || !bounded(right)) return ValueBounds::unbounded(node.type, mayMissing);

  if (!valueDouble(node.type)) {
    int64_t amin = left.intMin;
    int64_t amax = left.intMax;
    int64_t bmin = right.intMin;
    int64_t bmax = right.intMax;
    __int128 low = 0;
    __int128 high = 0;
    switch (node.opcode) {
      case ValueOpcode::ADD:
        low = (__int128)amin + bmin;
        high = (__int128)amax + bmax;
        break;
      case ValueOpcode::SUB:
        low = (__int128)amin - bmax;
        high = (__int128)amax - bmin;
        break;
      case ValueOpcode::MUL: {
        std::array<__int128, 4> products{
            (__int128)amin * bmin, (__int128)amin * bmax,
            (__int128)amax * bmin, (__int128)amax * bmax};
        low = *std::min_element(products.begin(), products.end());
        high = *std::max_element(products.begin(), products.end());
        break;
      }
      case ValueOpcode::MIN:
        low = std::min(amin, bmin);
        high = std::min(amax, bmax);
        break;
      case ValueOpcode::MAX:
        low = std::max(amin, bmin);
        high = std::max(amax, bmax);
        break;
      case ValueOpcode::NONE:
      case ValueOpcode::DEF:
      case ValueOpcode::DIV:
      case ValueOpcode::NEG:
      case ValueOpcode::ABS:
      case ValueOpcode::SQRT:
      case ValueOpcode::LOG:
      case ValueOpcode::LOG1P:
      case ValueOpcode::AVG:
      case ValueOpcode::LT:
      case ValueOpcode::LE:
      case ValueOpcode::GT:
      case ValueOpcode::GE:
      case ValueOpcode::EQ:
      case ValueOpcode::NE:
      case ValueOpcode::AND:
      case ValueOpcode::OR:
      case ValueOpcode::NOT:
      case ValueOpcode::IF:
      case ValueOpcode::RANDOM:
      case ValueOpcode::DECAY:
      case ValueOpcode::GEO_DISTANCE:
        throw std::runtime_error("invalid binary ValueExpr opcode");
    }
    if (low < std::numeric_limits<int64_t>::min() ||
        high > std::numeric_limits<int64_t>::max()) {
      bool exact = amin == amax && bmin == bmax && left.minAttained && right.minAttained
          && (!left.mayBeMissing || !right.mayBeMissing);
      return exact ? ValueBounds::invalid(node.type, BoundsInvalidity::INTEGER_OVERFLOW, mayMissing)
                   : ValueBounds::unbounded(node.type, mayMissing);
    }
    ValueBounds out = ValueBounds::integerRange((int64_t)low, (int64_t)high, mayMissing);
    out.type = node.type;
    attainBinaryBounds(out, left, right, (__int128)amin, (__int128)amax, (__int128)bmin,
                       (__int128)bmax, low, high, [&](auto a, auto b) {
      switch (node.opcode) {
        case ValueOpcode::ADD: return a + b;
        case ValueOpcode::SUB: return a - b;
        case ValueOpcode::MUL: return a * b;
        case ValueOpcode::MIN: return std::min(a, b);
        case ValueOpcode::MAX: return std::max(a, b);
        default: throw std::logic_error("invalid integer bounds operation");
      }
    });
    return out;
  }

  double amin = boundMinAsDouble(left);
  double amax = boundMaxAsDouble(left);
  double bmin = boundMinAsDouble(right);
  double bmax = boundMaxAsDouble(right);
  double low = 0.0;
  double high = 0.0;
  switch (node.opcode) {
    case ValueOpcode::ADD:
      low = amin + bmin;
      high = amax + bmax;
      break;
    case ValueOpcode::SUB:
      low = amin - bmax;
      high = amax - bmin;
      break;
    case ValueOpcode::MUL: {
      std::array<double, 4> products{
          amin * bmin, amin * bmax, amax * bmin, amax * bmax};
      low = *std::min_element(products.begin(), products.end());
      high = *std::max_element(products.begin(), products.end());
      break;
    }
    case ValueOpcode::DIV: {
      if (bmin <= 0.0 && bmax >= 0.0) {
        if (bmin == 0.0 && bmax == 0.0
            && right.minAttained && right.maxAttained) {
          return ValueBounds::unbounded(node.type, true, true);
        }
        return ValueBounds::unbounded(node.type, true);
      }
      std::array<double, 4> quotients{
          amin / bmin, amin / bmax, amax / bmin, amax / bmax};
      low = *std::min_element(quotients.begin(), quotients.end());
      high = *std::max_element(quotients.begin(), quotients.end());
      break;
    }
    case ValueOpcode::MIN:
      low = std::min(amin, bmin);
      high = std::min(amax, bmax);
      break;
    case ValueOpcode::MAX:
      low = std::max(amin, bmin);
      high = std::max(amax, bmax);
      break;
    case ValueOpcode::NONE:
    case ValueOpcode::DEF:
    case ValueOpcode::NEG:
    case ValueOpcode::ABS:
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P:
    case ValueOpcode::AVG:
    case ValueOpcode::LT:
    case ValueOpcode::LE:
    case ValueOpcode::GT:
    case ValueOpcode::GE:
    case ValueOpcode::EQ:
    case ValueOpcode::NE:
    case ValueOpcode::AND:
    case ValueOpcode::OR:
    case ValueOpcode::NOT:
    case ValueOpcode::IF:
    case ValueOpcode::RANDOM:
    case ValueOpcode::DECAY:
    case ValueOpcode::GEO_DISTANCE:
      throw std::runtime_error("invalid binary ValueExpr opcode");
  }
  if ((!std::isfinite(low) || !std::isfinite(high))
      && node.opcode != ValueOpcode::MIN
      && node.opcode != ValueOpcode::MAX) {
    bool exact = amin == amax && bmin == bmax && left.minAttained && right.minAttained
          && (!left.mayBeMissing || !right.mayBeMissing);
    return exact ? ValueBounds::invalid(node.type, BoundsInvalidity::POSITIVE_INFINITY, mayMissing)
                 : ValueBounds::unbounded(node.type, mayMissing);
  }
  ValueBounds out = ValueBounds::floatingRange(low, high, mayMissing);
  out.type = node.type;
  attainBinaryBounds(out, left, right, amin, amax, bmin, bmax, low, high, [&](double a, double b) {
    switch (node.opcode) {
      case ValueOpcode::ADD: return a + b;
      case ValueOpcode::SUB: return a - b;
      case ValueOpcode::MUL: return a * b;
      case ValueOpcode::DIV: return a / b;
      case ValueOpcode::MIN: return std::min(a, b);
      case ValueOpcode::MAX: return std::max(a, b);
      default: throw std::logic_error("invalid floating bounds operation");
    }
  });
  return out;
}

// A lazily evaluated operand's invalidity proves nothing about the result.
ValueBounds lazyOperand(const ValueBounds& bounds) {
  return invalid(bounds) ? ValueBounds::unbounded(bounds.type, true) : bounds;
}

ValueBounds propagateBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  if (node.opcode == ValueOpcode::DEF) {
    const ValueBounds& first = args[0];
    const ValueBounds& second = args[1];
    if (invalid(first)) return retag(first, node.type);
    if (first.alwaysMissing) return promoteBounds(second, node.type);
    if (!first.mayBeMissing) return promoteBounds(first, node.type);
    ValueBounds fallback = lazyOperand(second);
    bool mayMissing = first.mayBeMissing && fallback.mayBeMissing;
    bool alwaysMissing = first.alwaysMissing && fallback.alwaysMissing;
    if (!bounded(first) || !bounded(fallback)) {
      return ValueBounds::unbounded(node.type, mayMissing, alwaysMissing);
    }
    if (valueDouble(node.type)) {
      ValueBounds out = ValueBounds::floatingRange(
          std::min(boundMinAsDouble(first), boundMinAsDouble(fallback)),
          std::max(boundMaxAsDouble(first), boundMaxAsDouble(fallback)), mayMissing);
      out.type = node.type;
      out.minAttained = out.doubleMin == boundMinAsDouble(first) && first.minAttained;
      out.maxAttained = out.doubleMax == boundMaxAsDouble(first) && first.maxAttained;
      return out;
    }
    ValueBounds out = ValueBounds::integerRange(std::min(first.intMin, fallback.intMin),
                                           std::max(first.intMax, fallback.intMax), mayMissing);
    out.type = node.type;
    out.minAttained = out.intMin == first.intMin && first.minAttained;
    out.maxAttained = out.intMax == first.intMax && first.maxAttained;
    return out;
  }
  if (unaryOpcode(node.opcode)) {
    return unaryBounds(node, args[0]);
  }
  if (reducerOpcode(node.opcode) && node.childCount == 1) {
    ValueBounds out = args[0];
    out.type = node.type;
    bool oneValue = singleton(args[0]);
    out.minAttained = args[0].minAttained && (node.opcode == ValueOpcode::MIN || oneValue);
    out.maxAttained = args[0].maxAttained && (node.opcode == ValueOpcode::MAX || oneValue);
    if (node.opcode == ValueOpcode::AVG) {
      if (bounded(out)) {
        out.doubleMin = boundMinAsDouble(args[0]);
        out.doubleMax = boundMaxAsDouble(args[0]);
      }
      out.type = ValueType::DOUBLE;
    }
    return out;
  }
  return binaryBounds(node, args[0], args[1]);
}

ValueBounds sumBounds(const ValueNode& node,
                      std::span<const ValueBounds> args) {
  if (invalid(args[0])) return retag(args[0], node.type);
  return ValueBounds::unbounded(node.type, true, args[0].alwaysMissing);
}

// A median lies within its array's bounds.
ValueBounds medianBounds(const ValueNode& node,
                         std::span<const ValueBounds> args) {
  if (invalid(args[0])) return retag(args[0], node.type);
  ValueBounds out = args[0];
  if (bounded(out)) {
    out.doubleMin = boundMinAsDouble(args[0]);
    out.doubleMax = boundMaxAsDouble(args[0]);
  }
  out.type = ValueType::DOUBLE;
  return out;
}

ValueBounds countBounds(const ValueNode& node,
                        std::span<const ValueBounds> args) {
  if (invalid(args[0])) return retag(args[0], node.type);
  if (args[0].alwaysMissing) return ValueBounds::integerValue(0);
  if (!valueArray(args[0].type) && args[0].type != ValueType::COLUMN_ONLY) {
    if (!args[0].mayBeMissing) return ValueBounds::integerValue(1);
    ValueBounds out = ValueBounds::integerRange(0, 1);
    out.minAttained = false;
    out.maxAttained = false;
    return out;
  }
  ValueBounds out = ValueBounds::integerRange(
      0, std::numeric_limits<int64_t>::max());
  out.minAttained = false;
  out.maxAttained = false;
  return out;
}

// 1: every present value is truthy; 0: every present value is zero;
// -1: unknown.
int boundsTruth(const ValueBounds& bounds) {
  if (!bounded(bounds) || bounds.alwaysMissing) return -1;
  double low = boundMinAsDouble(bounds);
  double high = boundMaxAsDouble(bounds);
  if (low > 0.0 || high < 0.0) return 1;
  if (low == 0.0 && high == 0.0) return 0;
  return -1;
}

ValueBounds truthBounds(int truth, bool mayBeMissing) {
  if (truth >= 0) {
    auto out = mayBeMissing ? ValueBounds::integerRange(truth, truth, true) : ValueBounds::integerValue(truth);
    return out;
  }
  ValueBounds out = ValueBounds::integerRange(0, 1, mayBeMissing);
  out.minAttained = false;
  out.maxAttained = false;
  return out;
}

ValueBounds comparisonBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  const ValueBounds& left = args[0];
  const ValueBounds& right = args[1];
  if (invalid(left)) return retag(left, node.type);
  if (invalid(right)) return retag(right, node.type);
  if (left.alwaysMissing || right.alwaysMissing) {
    return ValueBounds::unbounded(node.type, true, true);
  }
  bool mayMissing = left.mayBeMissing || right.mayBeMissing;
  if (!bounded(left) || !bounded(right)) return truthBounds(-1, mayMissing);
  auto decide = [&](auto amin, auto amax, auto bmin, auto bmax) {
    bool equal = amin == amax && bmin == bmax && amin == bmin;
    bool disjoint = amax < bmin || amin > bmax;
    switch (node.opcode) {
      case ValueOpcode::LT: return amax < bmin ? 1 : amin >= bmax ? 0 : -1;
      case ValueOpcode::LE: return amax <= bmin ? 1 : amin > bmax ? 0 : -1;
      case ValueOpcode::GT: return amin > bmax ? 1 : amax <= bmin ? 0 : -1;
      case ValueOpcode::GE: return amin >= bmax ? 1 : amax < bmin ? 0 : -1;
      case ValueOpcode::EQ: return equal ? 1 : disjoint ? 0 : -1;
      case ValueOpcode::NE: return equal ? 0 : disjoint ? 1 : -1;
      case ValueOpcode::NONE:
      case ValueOpcode::DEF:
      case ValueOpcode::ADD:
      case ValueOpcode::SUB:
      case ValueOpcode::MUL:
      case ValueOpcode::DIV:
      case ValueOpcode::NEG:
      case ValueOpcode::ABS:
      case ValueOpcode::SQRT:
      case ValueOpcode::LOG:
      case ValueOpcode::LOG1P:
      case ValueOpcode::MIN:
      case ValueOpcode::MAX:
      case ValueOpcode::AVG:
      case ValueOpcode::AND:
      case ValueOpcode::OR:
      case ValueOpcode::NOT:
      case ValueOpcode::IF:
      case ValueOpcode::RANDOM:
      case ValueOpcode::DECAY:
      case ValueOpcode::GEO_DISTANCE:
        throw std::logic_error("invalid comparison ValueExpr opcode");
    }
    std::unreachable();
  };
  int truth = valueDouble(left.type) || valueDouble(right.type)
      ? decide(boundMinAsDouble(left), boundMaxAsDouble(left),
               boundMinAsDouble(right), boundMaxAsDouble(right))
      : decide(left.intMin, left.intMax, right.intMin, right.intMax);
  return truthBounds(truth, mayMissing);
}

ValueBounds logicalBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  const ValueBounds& left = args[0];
  if (invalid(left)) return retag(left, node.type);
  if (left.alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
  int leftTruth = boundsTruth(left);
  if (node.opcode == ValueOpcode::NOT) {
    return truthBounds(leftTruth < 0 ? -1 : 1 - leftTruth, left.mayBeMissing);
  }
  int shortCircuit = node.opcode == ValueOpcode::AND ? 0 : 1;
  if (leftTruth == shortCircuit) return truthBounds(leftTruth, left.mayBeMissing);
  ValueBounds right = lazyOperand(args[1]);
  bool mayMissing = left.mayBeMissing || right.mayBeMissing || right.alwaysMissing;
  int rightTruth = boundsTruth(right);
  if (leftTruth < 0) {
    // The result is either the short-circuit constant or the right side's truth.
    return truthBounds(rightTruth == shortCircuit ? shortCircuit : -1, mayMissing);
  }
  if (right.alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
  return truthBounds(rightTruth, mayMissing);
}

ValueBounds ifBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  const ValueBounds& condition = args[0];
  if (invalid(condition)) return retag(condition, node.type);
  if (condition.alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
  auto branch = [&](const ValueBounds& bounds) {
    ValueBounds out = promoteBounds(lazyOperand(bounds), node.type);
    out.mayBeMissing = out.mayBeMissing || condition.mayBeMissing;
    if (condition.mayBeMissing) out.minAttained = out.maxAttained = false;
    return out;
  };
  int truth = boundsTruth(condition);
  if (truth == 1) return branch(args[1]);
  if (truth == 0) return branch(args[2]);
  ValueBounds then = branch(args[1]);
  ValueBounds otherwise = branch(args[2]);
  if (then.alwaysMissing && otherwise.alwaysMissing) {
    return ValueBounds::unbounded(node.type, true, true);
  }
  if (then.alwaysMissing || otherwise.alwaysMissing) {
    ValueBounds out = then.alwaysMissing ? otherwise : then;
    out.mayBeMissing = true;
    out.minAttained = out.maxAttained = false;
    return out;
  }
  bool mayMissing = then.mayBeMissing || otherwise.mayBeMissing;
  if (!bounded(then) || !bounded(otherwise)) {
    return ValueBounds::unbounded(node.type, mayMissing);
  }
  ValueBounds out = valueDouble(node.type)
      ? ValueBounds::floatingRange(std::min(then.doubleMin, otherwise.doubleMin),
                              std::max(then.doubleMax, otherwise.doubleMax), mayMissing)
      : ValueBounds::integerRange(std::min(then.intMin, otherwise.intMin),
                             std::max(then.intMax, otherwise.intMax), mayMissing);
  out.type = node.type;
  out.minAttained = false;
  out.maxAttained = false;
  return out;
}

ValueBounds randomBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  bool mayMissing = false;
  if (args.size() == 2) {
    if (invalid(args[1])) return retag(args[1], node.type);
    if (args[1].alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
    mayMissing = args[1].mayBeMissing;
  }
  ValueBounds out = ValueBounds::floatingRange(0.0, 1.0 - 0x1p-24, mayMissing);
  out.minAttained = false;
  out.maxAttained = false;
  return out;
}

ValueBounds geoDistanceBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  if (invalid(args[0])) return retag(args[0], node.type);
  if (args[0].alwaysMissing) return ValueBounds::unbounded(node.type, true, true);
  ValueBounds out = ValueBounds::floatingRange(
      0.0, geo::EARTH_MEAN_RADIUS_METERS * 2.0 * std::asin(1.0), args[0].mayBeMissing);
  out.type = node.type;
  out.minAttained = false;
  out.maxAttained = false;
  return out;
}

ValueBounds decayBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  const ValueBounds& input = args[0];
  if (input.alwaysMissing) return ValueBounds::floatingValue(1.0);
  if (!bounded(input)) {
    ValueBounds out = ValueBounds::floatingRange(0.0, 1.0);
    out.minAttained = out.maxAttained = false;
    return out;
  }
  ValueResult origin = args[1].type == ValueType::INT64
      ? ValueResult::integer(args[1].intMin) : ValueResult::floating(args[1].doubleMin);
  ValueResult low = valueDouble(input.type)
      ? ValueResult::floating(input.doubleMin) : ValueResult::integer(input.intMin);
  ValueResult high = valueDouble(input.type)
      ? ValueResult::floating(input.doubleMax) : ValueResult::integer(input.intMax);
  double scale = boundMinAsDouble(args[2]);
  double offset = args.size() > 3 ? boundMinAsDouble(args[3]) : 0.0;
  double a = decayDistance(low, origin, offset);
  double b = decayDistance(high, origin, offset);
  double near = std::min(a, b);
  double far = std::max(a, b);
  bool nearAttained = (a == near && input.minAttained) || (b == near && input.maxAttained);
  bool farAttained = (a == far && input.minAttained) || (b == far && input.maxAttained);
  bool spansOrigin = low.type == ValueType::INT64 && origin.type == ValueType::INT64
      ? low.intValue <= origin.intValue && origin.intValue <= high.intValue
      : boundMinAsDouble(input) <= boundMinAsDouble(args[1])
          && boundMinAsDouble(args[1]) <= boundMaxAsDouble(input);
  if (spansOrigin && near != 0.0) {
    near = 0.0;
    nearAttained = false;
  }
  ValueBounds out = ValueBounds::floatingRange(decayScore(node, far, scale), decayScore(node, near, scale));
  out.minAttained = farAttained && !valueArray(input.type);
  out.maxAttained = nearAttained;
  if (input.mayBeMissing && out.doubleMax != 1.0) {
    out.doubleMax = 1.0;
    out.maxAttained = false;
  }
  return out;
}

ValueResult decodeDecimalResult(ValueResult value, const DecimalScale& scale) {
  if (!value.valid) return ValueResult::missing(ValueType::DOUBLE);
  return ValueResult::floating(value.type == ValueType::DOUBLE ? scale(value.doubleValue) : scale(value.intValue));
}

ValueResult evalDecimalPoint(BoundValueProgram& program, const ValueNode& node, int32_t docid, float score) {
  auto value = program.evalNode(node.children[0], docid, score);
  if (valueArray(node.type)) {
    if (!value.valid) return ValueResult::missing(node.type);
    return ValueResult::arrayValue(node.type, (uint32_t)(&node - program.program.nodes.data()),
                                   docid, score, value.array.size);
  }
  return decodeDecimalResult(value, DECIMAL_SCALES[program.program.nodes[node.children[1]].intValue]);
}

ValueResult evalDecimalElement(BoundValueProgram& program, const ValueNode& node,
    const ValueArrayRef& array, int64_t index) {
  auto input = program.evalNode(node.children[0], array.docid, array.score);
  return decodeDecimalResult(program.evalArrayElement(input.array, index),
      DECIMAL_SCALES[program.program.nodes[node.children[1]].intValue]);
}

ValueBounds decimalBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  const auto& input = args[0];
  if (!bounded(input)) return ValueBounds::unbounded(node.type, input.mayBeMissing, input.alwaysMissing);
  auto scale = DECIMAL_SCALES[args[1].intMin];
  auto out = ValueBounds::floatingRange(scale(boundMinAsDouble(input)), scale(boundMaxAsDouble(input)), input.mayBeMissing);
  out.type = node.type;
  out.alwaysMissing = input.alwaysMissing;
  out.minAttained = input.minAttained;
  out.maxAttained = input.maxAttained;
  return out;
}

BucketScalar evalDecimalBucket(std::span<const BucketScalar> args, ValueType type, ValueNature nature) {
  unused(type, nature);
  const auto& input = args[0];
  if (!input.valid) return BucketScalar::failed(BucketValueType::DOUBLE, ValueNature::NUMBER, input.failure);
  auto scale = DECIMAL_SCALES[(size_t)args[1].intValue];
  return BucketScalar::floating(input.type == BucketValueType::DOUBLE ? scale(input.doubleValue) : scale(input.intValue));
}

constexpr ValueFunction FUNCTIONS[] = {
    {ValueOpcode::DEF, "def", defResolve, evalDefPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 2, 2, {SHARED, LAZY_SHARED}, nullptr, nullptr, NaturePolicy::SAME},
    {ValueOpcode::ADD, "add", addResolve, evalBinaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::ADD, 2>},
    {ValueOpcode::SUB, "sub", subResolve, evalBinaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::SUB, 2>},
    {ValueOpcode::MUL, "mul", mulResolve, evalBinaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 2, 2, {RAW, RAW},
     evalBucketOperation<ValueOpcode::MUL, 2>},
    {ValueOpcode::DIV, "div", divResolve, evalBinaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 2, 2, {RAW, RAW},
     evalBucketOperation<ValueOpcode::DIV, 2>},
    {ValueOpcode::NEG, "neg", unaryDemote, evalUnaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 1, 1, {RAW},
     evalBucketOperation<ValueOpcode::NEG, 1>},
    {ValueOpcode::ABS, "abs", unaryDemote, evalUnaryPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 1, 1, {RAW},
     evalBucketOperation<ValueOpcode::ABS, 1>},
    {ValueOpcode::MIN, "min", minMaxResolve, evalMinMaxPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 1, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::MIN, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::MAX, "max", minMaxResolve, evalMinMaxPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 1, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::MAX, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::AVG, "avg", avgResolve, evalReducerPoint, evalFunctionBatch,
     propagateBounds, evalFunctionElement, 1, 1, {RAW}, nullptr, nullptr, NaturePolicy::DECIMAL},
    {ValueOpcode::NONE, "sum", sumResolve, evalSumPoint, evalFunctionBatch,
     sumBounds, evalSumElement, 1, 1, {RAW}, nullptr, nullptr, NaturePolicy::DECIMAL},
    {ValueOpcode::NONE, "median", medianResolve, evalMedianPoint,
     evalFunctionBatch, medianBounds, evalMedianElement, 1, 1, {RAW}, nullptr, nullptr,
     NaturePolicy::DECIMAL},
    {ValueOpcode::NONE, "count", countResolve, evalCountPoint,
     evalFunctionBatch, countBounds, evalCountElement, 1, 1, {ANY_VALUE}, nullptr},
    {ValueOpcode::LT, "lt", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::LT, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::LE, "lte", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::LE, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::GT, "gt", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::GT, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::GE, "gte", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::GE, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::EQ, "eq", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::EQ, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::NE, "ne", truthResolve, evalBinaryPoint, evalFunctionBatch,
     comparisonBounds, evalScalarOnlyElement, 2, 2, {SHARED, SHARED},
     evalBucketOperation<ValueOpcode::NE, 2>, nullptr, NaturePolicy::SAME},
    {ValueOpcode::AND, "and", truthResolve, evalLogicalPoint, evalFunctionBatch,
     logicalBounds, evalScalarOnlyElement, 2, 2, {RAW, LAZY_RAW},
     evalBucketOperation<ValueOpcode::AND, 2>},
    {ValueOpcode::OR, "or", truthResolve, evalLogicalPoint, evalFunctionBatch,
     logicalBounds, evalScalarOnlyElement, 2, 2, {RAW, LAZY_RAW},
     evalBucketOperation<ValueOpcode::OR, 2>},
    {ValueOpcode::NOT, "not", truthResolve, evalUnaryPoint, evalFunctionBatch,
     logicalBounds, evalScalarOnlyElement, 1, 1, {RAW},
     evalBucketOperation<ValueOpcode::NOT, 1>},
    {ValueOpcode::IF, "if", ifResolve, evalIfPoint, evalFunctionBatch,
     ifBounds, evalScalarOnlyElement, 3, 3, {RAW, LAZY_SHARED, LAZY_SHARED}, evalIfBucket, nullptr, NaturePolicy::SAME, 1},
    {ValueOpcode::RANDOM, "random", randomResolve, evalRandomPoint, evalFunctionBatch,
     randomBounds, evalScalarOnlyElement, 0, 2, {CONSTANT_RAW, RAW}, nullptr, prepareRandom, NaturePolicy::NUMBER, 0, false},
    {ValueOpcode::GEO_DISTANCE, "geo_distance", geoDistanceResolve, evalGeoDistancePoint,
     evalFunctionBatch, geoDistanceBounds, evalGeoDistanceElement, 3, 3,
     {GEO_POINT, CONSTANT_RAW, CONSTANT_RAW}, nullptr, prepareGeoDistance},
    {ValueOpcode::DECAY, "gauss_decay", decayResolve, evalDecayPoint, evalFunctionBatch,
     decayBounds, evalScalarOnlyElement, 3, 5,
     {RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW}, nullptr,
     prepareDecay<DecayShape::GAUSS>},
    {ValueOpcode::DECAY, "exp_decay", decayResolve, evalDecayPoint, evalFunctionBatch,
     decayBounds, evalScalarOnlyElement, 3, 5,
     {RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW}, nullptr,
     prepareDecay<DecayShape::EXP>},
    {ValueOpcode::DECAY, "linear_decay", decayResolve, evalDecayPoint, evalFunctionBatch,
     decayBounds, evalScalarOnlyElement, 3, 5,
     {RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW, CONSTANT_RAW}, nullptr,
     prepareDecay<DecayShape::LINEAR>},
};

static_assert(badOperandFlags(FUNCTIONS).empty(), badOperandFlags(FUNCTIONS));

[[noreturn]] void throwBindInvalid(const ValueProgram& program, const ValueNode& node,
                                   const ValueBounds& bounds) {
  if (node.kind == ValueNodeKind::FUNCTION && node.opcode == ValueOpcode::LOG) {
    std::string_view argument = program.nodes[node.children[0]].text;
    throw ValueEvaluationError(fmt::format(
        "log() is invalid over the segment bounds of '{}'; use log(max({}, 1)) to clamp "
        "or log1p({}) when that is the intended transform",
        argument, argument, argument));
  }
  if (node.kind == ValueNodeKind::FUNCTION && node.opcode == ValueOpcode::LOG1P) {
    throw ValueEvaluationError(
        "log1p() is invalid for a value <= -1 in this segment; clamp its argument first");
  }
  if (node.kind == ValueNodeKind::FUNCTION && node.opcode == ValueOpcode::SQRT) {
    throw ValueEvaluationError(
        "sqrt() is invalid for a negative value in this segment; clamp its argument first");
  }
  if (bounds.invalidity == BoundsInvalidity::INTEGER_OVERFLOW) {
    throw ValueEvaluationError(fmt::format(
        "{}() provably overflows int64 in this segment", node.text));
  }
  throw ValueEvaluationError(fmt::format(
      "{}() provably produces NaN or infinity in this segment", node.text));
}

} // namespace

const ValueFunction* ValueFunctionRegistry::decimalDecoder() {
  static const ValueFunction decoder{ValueOpcode::NONE, "decimal_value", unaryDouble,
      evalDecimalPoint, evalFunctionBatch, decimalBounds, evalDecimalElement,
      2, 2, {}, evalDecimalBucket, nullptr, NaturePolicy::RAW};
  return &decoder;
}

std::optional<ValueFunctionRegistry::DecimalComparison> ValueFunctionRegistry::decimalComparison(
    const ValueFunction* function, int scale, const api::Val& literal, bool reverse) {
  auto op = function->opcode;
  using Op = ValueOpcode;
  if (op != Op::LT && op != Op::LE && op != Op::GT && op != Op::GE && op != Op::EQ && op != Op::NE) return std::nullopt;
  if (reverse) {
    if (op == Op::LT) op = Op::GT;
    else if (op == Op::LE) op = Op::GE;
    else if (op == Op::GT) op = Op::LT;
    else if (op == Op::GE) op = Op::LE;
  }
  using Rounding = coerce::DecimalRounding;
  auto rounding = op == Op::GT || op == Op::LE ? Rounding::FLOOR
      : op == Op::LT || op == Op::GE ? Rounding::CEIL : Rounding::EXACT;
  coerce::DecimalError error;
  auto bound = coerce::parseScaledDecimal(literal, scale, rounding, error);
  if (!bound) return std::nullopt;
  if (op == Op::GT) {
    if (*bound == INT64_MAX) return std::nullopt;
    ++*bound;
  } else if (op == Op::LT) {
    if (*bound == INT64_MIN) return std::nullopt;
    --*bound;
  }
  if (op == Op::GT || op == Op::GE) return DecimalComparison{find("gte"), *bound};
  if (op == Op::LT || op == Op::LE) return DecimalComparison{find("lte"), *bound};
  return DecimalComparison{function, *bound};
}

BucketScalar ValueFunction::bucket(
    std::span<const BucketScalar> args, ValueType type, ValueNature nature) const {
  for (size_t i = 0; i < args.size(); i++) {
    if (!operands[i].lazy && args[i].failure != AggregateFailure::NONE) {
      return BucketScalar::failed(type == ValueType::DOUBLE
          ? BucketValueType::DOUBLE : BucketValueType::INT128, nature, args[i].failure);
    }
  }
  return evalBucketScalar(args, type, nature);
}

ResolvedValue ValueFunction::resolveOperands(std::span<const ResolvedValue> args) const {
  for (size_t i = 0; i < args.size(); i++) {
    if (operands[i].kind == Kind::GEO_POINT) {
      if (args[i].nature != ValueNature::GEO_POINT) {
        throw std::runtime_error(fmt::format("argument {} is not a GEO_POINT value", i + 1));
      }
    } else if (operands[i].kind == Kind::DATE) {
      if (!valueDate(args[i].nature)) {
        throw std::runtime_error(fmt::format("argument {} is not a DATE value", i + 1));
      }
    } else if (operands[i].kind == Kind::NUMERIC) {
      requireNumeric(args.subspan(i, 1));
    }
  }
  return resolve(args);
}

ValueBounds ValueFunction::bounds(
    const ValueNode& node, std::span<const ValueBounds> args) const {
  for (size_t i = 0; i < args.size(); i++) {
    if (!operands[i].lazy && invalid(args[i])) return retag(args[i], node.type);
  }
  return boundsPropagate(node, args);
}

ValueBounds ValueProgram::constantBounds(uint32_t index) const {
  const ValueNode& node = nodes[index];
  if (node.kind == ValueNodeKind::MISSING) return ValueBounds::unbounded(node.type, true, true);
  if (node.type == ValueType::INT64) return ValueBounds::integerValue(node.intValue);
  if (node.type == ValueType::DOUBLE) return ValueBounds::floatingValue(node.doubleValue);
  if (node.arraySize == 0) {
    ValueBounds out = ValueBounds::unbounded(node.type, true, true);
    return out;
  }
  if (node.type == ValueType::INT64_ARRAY) {
    auto begin = intArrays.begin() + node.arrayOffset;
    auto [min, max] = std::minmax_element(begin, begin + node.arraySize);
    ValueBounds out = ValueBounds::observedInteger(*min, *max);
    out.type = node.type;
    return out;
  }
  auto begin = doubleArrays.begin() + node.arrayOffset;
  auto [min, max] = std::minmax_element(begin, begin + node.arraySize);
  ValueBounds out = ValueBounds::observedFloating(*min, *max);
  out.type = node.type;
  return out;
}

namespace {

// The core table followed by every family table, in one stable sequence so a
// function's address is the same whichever way it is looked up.
ValueFunctionRegistry::Entries allFunctions() {
  static const std::array<std::span<const ValueFunction>, 5> tables{
      FUNCTIONS, valueMathFunctions(), valueDateFunctions(), valueGeoFunctions(), valueHashFunctions()};
  return ValueFunctionRegistry::Entries{std::span<const std::span<const ValueFunction>>(tables)};
}

} // namespace

const ValueFunction* ValueFunctionRegistry::findBuiltin(std::string_view name) {
  if (name == "ln") name = "log";
  for (const ValueFunction& function : allFunctions()) {
    if (function.name == name) return &function;
  }
  return nullptr;
}

const ValueFunction* ValueFunctionRegistry::find(std::string_view name) {
  if (const ValueFunction* function = findBuiltin(name)) return function;
  return PluginValueFunctionRegistry::global().find(name);
}

ValueFunctionRegistry::Entries ValueFunctionRegistry::entries() {
  return allFunctions();
}

const ValueFunction* ValueFunctionRegistry::findComponent(ValueFunction::Kind kind,
                                                           std::string_view name) {
  for (const ValueFunction& function : allFunctions()) {
    if (!function.component.empty() && function.operands[0].kind == kind
        && function.component == name) return &function;
  }
  return nullptr;
}

std::string ValueFunctionRegistry::componentNames(ValueFunction::Kind kind) {
  std::string names;
  for (const ValueFunction& function : allFunctions()) {
    if (function.component.empty() || function.operands[0].kind != kind) continue;
    if (!names.empty()) names += ", ";
    names += function.component;
  }
  return names;
}

std::string ValueFunctionRegistry::arrayReducerNames() {
  std::vector<std::string_view> names;
  std::array<ResolvedValue, 1> array{{
      {ValueType::INT64_ARRAY, ValueNature::NUMBER}}};
  for (const ValueFunction& function : allFunctions()) {
    if (function.minArity > 1 || function.maxArity < 1) continue;
    try {
      ResolvedValue resolved = function.resolveOperands(array);
      if (!valueArray(resolved.type)
          && resolved.type != ValueType::COLUMN_ONLY) {
        names.push_back(function.name);
      }
    } catch (const std::exception&) {
    }
  }
  std::string result;
  for (size_t i = 0; i < names.size(); i++) {
    if (i != 0) result += i + 1 == names.size() ? ", or " : ", ";
    result += names[i];
    result += "(...)";
  }
  return result;
}

std::string ValueProgram::describeDateSources(uint32_t node) const {
  std::string result;
  std::unordered_set<std::string_view> fields;
  walkNodes(node, [&](uint32_t index) {
    const ValueNode& value = nodes[index];
    if (value.kind == ValueNodeKind::COLUMN && valueDate(value.nature)
        && fields.insert(value.text).second) {
      if (!result.empty()) result += ", ";
      result += fmt::format("'{}' ({})", value.text, valueNatureName(value.nature));
    }
  });
  return result;
}

namespace {

// A variable is its value: two programs that differ only in how a constant was
// spelled are the same program.
ValueNodeKind identityKind(const ValueNode& node) {
  return node.kind == ValueNodeKind::VARIABLE ? ValueNodeKind::CONSTANT : node.kind;
}

// Identity of one node given the identity of its children, which the caller
// has already reduced to node indices that are equal exactly when the child
// values are.
size_t nodeHash(const ValueProgram& program, const ValueNode& node) {
  size_t out = 0;
  auto add = [&](auto value) {
    out ^= std::hash<decltype(value)>{}(value) + (size_t)0x9e3779b9 + (out << 6) + (out >> 2);
  };
  auto kind = identityKind(node);
  add((uint8_t)kind);
  add((uint8_t)node.type);
  add((uint8_t)node.nature);
  if (kind == ValueNodeKind::CONSTANT) {
    if (node.type == ValueType::INT64) add(node.intValue);
    else if (node.type == ValueType::DOUBLE) add(std::bit_cast<uint64_t>(node.doubleValue));
    else {
      add(node.arraySize);
      for (uint32_t i = 0; i < node.arraySize; i++) {
        if (node.type == ValueType::INT64_ARRAY) add(program.intArrays[node.arrayOffset + i]);
        else add(std::bit_cast<uint64_t>(program.doubleArrays[node.arrayOffset + i]));
      }
    }
  } else if (kind == ValueNodeKind::COLUMN) {
    add(node.text);
    add((uint8_t)node.columnType);
    add(node.columnMultiValued);
    add(node.columnIndexed);
    if (node.source) {
      add(node.ownerPath);
      add(node.source->path());
    }
  } else if (kind == ValueNodeKind::FUNCTION) {
    add(node.function);
    add(node.plugin);
    add((uint8_t)node.opcode);
    add(node.intValue);
    add(node.intValue2);
    add(std::bit_cast<uint64_t>(node.doubleValue));
    add(node.childCount);
    for (uint8_t i = 0; i < node.childCount; i++) add(node.children[i]);
  }
  return out;
}

bool nodeEqual(const ValueProgram& a, const ValueNode& left,
               const ValueProgram& b, const ValueNode& right) {
  if (identityKind(left) != identityKind(right)
      || left.type != right.type || left.nature != right.nature) return false;
  switch (identityKind(left)) {
    case ValueNodeKind::CONSTANT:
      if (left.type == ValueType::INT64) return left.intValue == right.intValue;
      if (left.type == ValueType::DOUBLE) {
        return std::bit_cast<uint64_t>(left.doubleValue)
            == std::bit_cast<uint64_t>(right.doubleValue);
      }
      if (left.arraySize != right.arraySize) return false;
      for (uint32_t i = 0; i < left.arraySize; i++) {
        if (left.type == ValueType::INT64_ARRAY) {
          if (a.intArrays[left.arrayOffset + i] != b.intArrays[right.arrayOffset + i]) return false;
        } else if (std::bit_cast<uint64_t>(a.doubleArrays[left.arrayOffset + i])
            != std::bit_cast<uint64_t>(b.doubleArrays[right.arrayOffset + i])) {
          return false;
        }
      }
      return true;
    case ValueNodeKind::COLUMN:
      return left.text == right.text && left.columnType == right.columnType
          && left.columnMultiValued == right.columnMultiValued
          && left.columnIndexed == right.columnIndexed
          && left.ownerPath == right.ownerPath
          && (left.source == nullptr) == (right.source == nullptr)
          && (!left.source || left.source->path() == right.source->path());
    case ValueNodeKind::FUNCTION:
      // Plugin calls are equal only to themselves: their arguments are
      // the call object's.
      return left.function == right.function && left.plugin == right.plugin
          && left.opcode == right.opcode
          && left.childCount == right.childCount && left.intValue == right.intValue
          && left.intValue2 == right.intValue2
          && std::bit_cast<uint64_t>(left.doubleValue) == std::bit_cast<uint64_t>(right.doubleValue)
          && std::equal(left.children.begin(), left.children.begin() + left.childCount,
                        right.children.begin());
    case ValueNodeKind::MISSING:
    case ValueNodeKind::SCORE:
    case ValueNodeKind::DOCID:
      return true;
    case ValueNodeKind::VARIABLE:
      assert(false);
      return false;
  }
  return false;
}

} // namespace

bool ValueProgram::structurallyEqual(const ValueProgram& other) const {
  // retainRoot() left each program with one node per distinct value, numbered
  // in postorder from the root, so equal programs have equal node vectors.
  return std::ranges::equal(nodes, other.nodes, [&](const ValueNode& left, const ValueNode& right) {
    return nodeEqual(*this, left, other, right);
  });
}

void ValueProgram::retainRoot() {
  std::vector<ValueNode> kept;
  auto hash = [&](uint32_t index) { return nodeHash(*this, kept[index]); };
  auto equal = [&](uint32_t left, uint32_t right) {
    return nodeEqual(*this, kept[left], *this, kept[right]);
  };
  std::unordered_set<uint32_t, decltype(hash), decltype(equal)> distinct(0, hash, equal);
  std::vector<uint32_t> remap(nodes.size());
  walkNodes(rootNode, [&](uint32_t index) {
    ValueNode node = nodes[index];
    for (uint8_t child = 0; child < node.childCount; child++) {
      node.children[child] = remap[node.children[child]];
    }
    kept.push_back(node);
    auto [found, added] = distinct.insert((uint32_t)kept.size() - 1);
    if (!added) kept.pop_back();
    remap[index] = *found;
  });
  rootNode = remap[rootNode];
  assert(rootNode + 1 == kept.size());
  nodes.assign(kept.begin(), kept.end());
  needsScore = false;
  std::vector<uint8_t> uses(nodes.size());
  for (ValueNode& node : nodes) {
    node.flags = node.kind == ValueNodeKind::SCORE ? ValueNode::READS_SCORE : 0;
    needsScore = needsScore || node.kind == ValueNodeKind::SCORE;
    for (uint8_t i = 0; i < node.childCount; i++) {
      uint32_t child = node.children[i];
      node.flags |= nodes[child].flags & ValueNode::READS_SCORE;
      if (uses[child] < 2) uses[child]++;
      // Lazy array callbacks revisit scalar operands for every element.
      if (valueArray(node.type) && !valueArray(nodes[child].type)) uses[child] = 2;
    }
  }
  for (uint32_t i = 0; i < nodes.size(); i++) {
    // Columns already cache their document cursor; other leaves are cheaper
    // to evaluate directly than to look up a memo.
    if (uses[i] > 1 && nodes[i].kind == ValueNodeKind::FUNCTION) nodes[i].flags |= ValueNode::SHARED;
  }
}

BoundValueProgram* ValueProgram::bind(MemPool& pool,
                                      IndexReader::Segment& segment, ValueFieldInfos fields) const {
  return pool.make<BoundValueProgram>(pool, *this, segment, fields);
}

namespace {

// Column endpoints in the stored encoding (see DecodedFieldRecord::scalarBounds)
// to bounds over the decoded values.
// Segment-wide endpoints are observed values; a leaf zone's are only a range.
ValueBounds decodeColumnBounds(const ValueNode& node, int64_t min, int64_t max,
                               bool mayBeMissing, bool observed) {
  ValueBounds out;
  if (node.columnType == FieldType::FLOAT) {
    double lo = (double)sortableInt32ToFloat((int32_t)min);
    double hi = (double)sortableInt32ToFloat((int32_t)max);
    out = observed ? ValueBounds::observedFloating(lo, hi, mayBeMissing)
                   : ValueBounds::floatingRange(lo, hi, mayBeMissing);
  } else if (node.columnType == FieldType::DOUBLE) {
    double lo = sortableInt64ToDouble(min);
    double hi = sortableInt64ToDouble(max);
    out = observed ? ValueBounds::observedFloating(lo, hi, mayBeMissing)
                   : ValueBounds::floatingRange(lo, hi, mayBeMissing);
  } else {
    out = observed ? ValueBounds::observedInteger(min, max, mayBeMissing)
                   : ValueBounds::integerRange(min, max, mayBeMissing);
  }
  out.type = node.type;
  if (valueDouble(node.type) && bounded(out)
      && (std::isnan(out.doubleMin) || std::isnan(out.doubleMax))) {
    // NaN column values evaluate as missing. Encoded endpoint metadata
    // cannot exclude those values to recover the non-NaN interval.
    return ValueBounds::unbounded(node.type, true);
  }
  return out;
}

} // namespace

BoundValueProgram::BoundValueProgram(MemPool& pool, const ValueProgram& program,
                                     IndexReader::Segment& segment, ValueFieldInfos fields)
    : pool(&pool), program(program), segment(&segment),
      nodes(pool.make_span<BoundValueNode>(program.nodes.size())) {
  uint32_t windowColumnCount = 0;
  for (uint32_t index = 0; index < program.nodes.size(); index++) {
    const ValueNode& node = program.nodes[index];
    BoundValueNode& bound = nodes[index];
    if (node.flags & ValueNode::SHARED) bound.memo = pool.make<ValueMemo>();
    if (node.kind == ValueNodeKind::MISSING || node.kind == ValueNodeKind::CONSTANT
        || node.kind == ValueNodeKind::VARIABLE) {
      bound.bounds = program.constantBounds(index);
    } else if (node.kind == ValueNodeKind::SCORE) {
      bound.bounds = ValueBounds::unbounded(ValueType::DOUBLE);
    } else if (node.kind == ValueNodeKind::DOCID) {
      int32_t maxDoc = segment.maxDoc();
      bound.bounds = maxDoc == 0 ? ValueBounds::unbounded(ValueType::INT64, true, true)
                                : ValueBounds::observedInteger(segment.base,
                                                       segment.base + maxDoc - 1);
    } else if (node.kind == ValueNodeKind::COLUMN) {
      auto& source = node.source ? node.source->segments()[(size_t)segment.ord] : segment;
      auto* fieldInfo = fields[index].at(source);
      const auto* number = fieldInfo ? fieldInfo->numberColumn() : nullptr;
      if (node.type == ValueType::COLUMN_ONLY && fieldInfo && (fieldInfo->ordColumn() || fieldInfo->bytesColumn())) {
        bound.stringColumn = pool.make<BoundStringColumn>(source.postingsReader(), *fieldInfo);
        bound.bounds = ValueBounds::unbounded(node.type,
            node.source || fieldInfo->docsWithField < source.maxDoc());
      } else if (node.type != ValueType::COLUMN_ONLY && number) {
        bound.column.emplace(source.postingsReader(), *fieldInfo);
        bound.iterator.emplace(*bound.column);
        bound.bulkIterator.emplace(*bound.column);
        bool missing = node.source || bound.column->docsWithField() < source.maxDoc();
        const auto* encoded = fieldInfo->scalarBounds();
        if (encoded) {
          bound.bounds = decodeColumnBounds(node, encoded->min, encoded->max, missing, true);
        } else {
          // Geo point columns keep geo bounds, not scalar ones: no scalar bounds
          // means no values only when the column has no docs.
          bound.bounds = ValueBounds::unbounded(node.type, missing,
                                                bound.column->docsWithField() == 0);
        }
        // Every stored value is a value unless the column can hold NaN: a
        // FLOAT or DOUBLE one whose extremes are not both numbers (NaN
        // sorts outside the infinities, so numbers at both ends exclude it).
        // Read from the encoded extremes: decodeColumnBounds widens a NaN
        // extreme to unbounded.
        bool floating = node.columnType == FieldType::FLOAT || node.columnType == FieldType::DOUBLE;
        bool numbers = false;
        if (floating && encoded) {
          auto decode = [&](int64_t bits) {
            return node.columnType == FieldType::FLOAT ? (double)sortableInt32ToFloat((int32_t)bits)
                                                       : sortableInt64ToDouble(bits);
          };
          numbers = !std::isnan(decode(encoded->min)) && !std::isnan(decode(encoded->max));
        }
        bound.storedAreValues = !floating || numbers;
        // Leaf zones are per value rank, which is the document rank only when
        // this segment's column has one value per document. That can hold for
        // a multi-valued field too, so ask the column and not the node type.
        if (FieldType::isNumericColumn(node.columnType)
            && !bound.column->multiValued() && encoded != nullptr && !node.source) {
          bound.hasWindowBounds = true;
          windowColumnCount++;
        }
      } else {
        bound.bounds = ValueBounds::unbounded(node.type, true, true);
      }
      if (node.source && (bound.stringColumn || bound.column)) {
        assert(&source.segmentCore() == &segment.segmentCore());
        OwnershipMapper mapper(segment.segmentCore(), node.ownerPath, node.source->path());
        auto* shape = bound.stringColumn ? &bound.stringColumn->shape
            : pool.make<ColumnShape>(source.postingsReader(), *fieldInfo);
        bound.mapping = pool.make<BoundColumnRange>(pool, mapper, *shape);
      }
    } else if (node.plugin != nullptr) {
      bound.plugin = node.plugin->bind(segment, pool);
      if (bound.plugin == nullptr) {
        throw std::logic_error(fmt::format("plugin value function {}() bound no segment", node.text));
      }
    } else if (singleValueReducer(node) && !disableSingleValueColumnsForTests) {
      // Children bind first. A column without end value ranks holds at most
      // one value per document in this segment, so the reducer is that value.
      uint32_t child = node.children[0];
      const ValueNode& column = program.nodes[child];
      const BoundValueNode& input = nodes[child];
      if (column.kind == ValueNodeKind::COLUMN && valueArray(column.type) && !column.source
          && input.column && input.mapping == nullptr && !input.column->multiValued()) {
        bound.singleValueColumn = child;
      }
    }
  }
  if (windowColumnCount > 0) {
    windowColumns = pool.make_span<uint32_t>(windowColumnCount);
    windowColumnCount = 0;
    for (uint32_t index = 0; index < nodes.size(); index++) {
      if (nodes[index].hasWindowBounds) windowColumns[windowColumnCount++] = index;
    }
  }
  propagateBounds(ValueBounds::unbounded(ValueType::DOUBLE));
}

void BoundValueProgram::propagateBounds(const ValueBounds& scoreBounds) {
  boundsCached = false;
  for (uint32_t index = 0; index < program.nodes.size(); index++) {
    const ValueNode& node = program.nodes[index];
    BoundValueNode& bound = nodes[index];
    if (node.kind == ValueNodeKind::SCORE) {
      bound.bounds = scoreBounds;
      bound.bounds.type = ValueType::DOUBLE;
    } else if (node.plugin != nullptr) {
      auto bounds = bound.plugin->bounds();
      bound.bounds = bounds.has_value() ? *bounds : ValueBounds::unbounded(node.type, true);
      bound.bounds.type = node.type;
    } else if (node.kind == ValueNodeKind::FUNCTION) {
      std::array<ValueBounds, VALUE_MAX_ARITY> children{};
      for (uint8_t child = 0; child < node.childCount; child++) {
        children[child] = nodes[node.children[child]].bounds;
      }
      bound.bounds = node.function->bounds(
          node, std::span<const ValueBounds>(children.data(), node.childCount));
    }
    if (invalid(bound.bounds) && bound.bounds.invalidNode == UINT32_MAX) {
      bound.bounds.invalidNode = index;
    }
  }
  const ValueBounds& root = nodes[program.rootNode].bounds;
  if (invalid(root)) throwBindInvalid(program, program.nodes[root.invalidNode], root);
  cachedScoreBounds = scoreBounds;
  boundsCached = true;
}

const ValueBounds& BoundValueProgram::boundsForScore(
    const ValueBounds& scoreBounds) {
  if (!boundsCached || cachedScoreBounds != scoreBounds) {
    propagateBounds(scoreBounds);
  }
  return nodes[program.rootNode].bounds;
}

int32_t BoundValueProgram::narrowColumnToWindow(uint32_t index, int32_t doc) {
  const ValueNode& node = program.nodes[index];
  BoundValueNode& bound = nodes[index];
  IntColReader& column = *bound.column;
  auto missingToEnd = [&] {
    bound.windowBounds = ValueBounds::unbounded(node.type, true, true);
    return (int32_t)PostingsReader::END;
  };
  constexpr int64_t LEAF = NumColumnFormat::LEAF_ZONE_SIZE;
  int64_t count = column.docsWithField();
  int64_t rank = doc;
  bool dense = column.docsReader().allRows();
  if (!dense) {
    if (bound.windowDocs == nullptr) {
      const auto* bitset = column.docsReader().bitset();
      if (bitset == nullptr) return missingToEnd();
      const auto& bits = *bitset;
      bound.windowDocs = pool->make<screaming::BitSet::Iterator>(bits);
      bound.windowSelector = pool->make<screaming::BitSet::Selector>(
          bits, pool->make_span<int32_t>((size_t)bits.nBuckets + 1));
    } else if (doc < bound.windowDocs->val()) {
      bound.windowDocs->reset();
    }
    int32_t found = doc > bound.windowDocs->val()
        ? bound.windowDocs->advance(doc) : bound.windowDocs->val();
    if (found == screaming::BitSet::END) return missingToEnd();
    rank = bound.windowDocs->rank();
  } else if (rank >= count) {
    return missingToEnd();
  }
  int64_t leaf = rank / LEAF;
  int64_t endRank = std::min((leaf + 1) * LEAF, count);
  int32_t lastDoc;
  if (dense) {
    lastDoc = (int32_t)endRank - 1;
  } else {
    lastDoc = endRank < count ? bound.windowSelector->select((int32_t)endRank) - 1
                              : (int32_t)PostingsReader::END;
  }
  bool mayBeMissing = !dense
      && (lastDoc == (int32_t)PostingsReader::END
          || (int64_t)lastDoc - doc + 1 != endRank - rank);
  NumBlockZone zone = column.leafMeta().leafZone(leaf);
  ValueBounds narrowed = decodeColumnBounds(
      node, zone.min, zone.max, mayBeMissing, false);
  // A leaf value need not be a matching doc's value, so nothing is attained.
  bound.windowBounds = narrowed;
  return lastDoc;
}

int32_t BoundValueProgram::columnWindowUpTo(int32_t doc) {
  int32_t upTo = PostingsReader::END;
  for (uint32_t index : windowColumns) {
    upTo = std::min(upTo, narrowColumnToWindow(index, doc));
  }
  return upTo;
}

const ValueBounds& BoundValueProgram::boundsForColumnWindow(
    const ValueBounds& scoreBounds) {
  if (windowScratch.empty()) {
    windowScratch = pool->make_span<ValueBounds>(nodes.size());
  }
  for (uint32_t index = 0; index < program.nodes.size(); index++) {
    const ValueNode& node = program.nodes[index];
    const BoundValueNode& bound = nodes[index];
    ValueBounds& out = windowScratch[index];
    if (node.kind == ValueNodeKind::SCORE) {
      out = scoreBounds;
      out.type = ValueType::DOUBLE;
    } else if (node.kind == ValueNodeKind::FUNCTION && node.plugin == nullptr) {
      std::array<ValueBounds, VALUE_MAX_ARITY> children{};
      for (uint8_t child = 0; child < node.childCount; child++) {
        children[child] = windowScratch[node.children[child]];
      }
      out = node.function->bounds(
          node, std::span<const ValueBounds>(children.data(), node.childCount));
    } else if (bound.hasWindowBounds) {
      out = bound.windowBounds;
    } else {
      out = bound.bounds;
    }
    if (invalid(out)) out = ValueBounds::unbounded(node.type, true);
  }
  return windowScratch[program.rootNode];
}

std::string_view BoundValueProgram::firstUnboundedNode() const {
  const ValueBounds& root = nodes[program.rootNode].bounds;
  if (root.certainty == BoundsCertainty::BOUNDED
      && !root.mayBeMissing && !root.alwaysMissing) {
    return {};
  }
  std::string_view blocker;
  program.walkNodes(program.rootNode, [&](uint32_t index) -> uint32_t {
    if (!blocker.empty()) return 0;
    const ValueBounds& value = nodes[index].bounds;
    if (bounded(value) && !value.mayBeMissing && !value.alwaysMissing) return 0u;
    const ValueNode& node = program.nodes[index];
    std::array<bool, VALUE_MAX_ARITY> contributes{};
    std::fill_n(contributes.begin(), node.childCount, true);
    if (node.opcode == ValueOpcode::DEF) {
      const ValueBounds& first = nodes[node.children[0]].bounds;
      contributes[0] = !first.alwaysMissing;
      contributes[1] = first.mayBeMissing || first.alwaysMissing;
    } else if (node.opcode == ValueOpcode::IF) {
      const ValueBounds& condition = nodes[node.children[0]].bounds;
      int truth = boundsTruth(condition);
      contributes[1] = !condition.alwaysMissing && truth != 0;
      contributes[2] = !condition.alwaysMissing && truth != 1;
    } else if (node.opcode == ValueOpcode::AND || node.opcode == ValueOpcode::OR) {
      const ValueBounds& left = nodes[node.children[0]].bounds;
      int shortCircuit = node.opcode == ValueOpcode::AND ? 0 : 1;
      contributes[1] = !left.alwaysMissing && boundsTruth(left) != shortCircuit;
    }
    uint32_t mask = 0;
    for (uint8_t i = 0; i < node.childCount; i++) {
      if (contributes[i]) mask |= 1u << i;
    }
    return mask;
  }, [&](uint32_t index) {
    const ValueBounds& value = nodes[index].bounds;
    if (blocker.empty() && (!bounded(value) || value.mayBeMissing || value.alwaysMissing)) {
      blocker = program.nodes[index].text;
    }
  });
  return blocker;
}

ValueResult BoundValueProgram::evalConstant(uint32_t index, int32_t docid, float score) const {
  const ValueNode& node = program.nodes[index];
  if (node.type == ValueType::INT64) return ValueResult::integer(node.intValue);
  if (node.type == ValueType::DOUBLE) return ValueResult::floating(node.doubleValue);
  return ValueResult::arrayValue(node.type, index, docid, score, node.arraySize);
}

inline LUXIR_INLINE void BoundValueProgram::seekColumn(uint32_t index, int32_t docid) {
  const ValueNode& node = program.nodes[index];
  BoundValueNode& bound = nodes[index];
  if (bound.cachedDoc != docid) {
    if (!bound.iterator || bound.iterator->docId() > docid) {
      bound.iterator.reset();
      bound.iterator.emplace(*bound.column);
    }
    int32_t found = bound.iterator->docId();
    if (found < docid) found = bound.iterator->advance(docid);
    bound.cachedDoc = docid;
    bound.cachedPresent = found == docid;
    if (bound.cachedPresent) {
      if (node.columnMultiValued && bound.column->multiValued()) {
        auto range = bound.column->getStartEndValueRank(bound.iterator->rank());
        bound.valueStart = range.first;
        bound.valueEnd = range.second;
      } else {
        bound.valueStart = bound.iterator->rank();
        bound.valueEnd = bound.valueStart + 1;
      }
    }
  }
}

ValueResult BoundValueProgram::evalColumn(uint32_t index, int32_t docid, float score) {
  const ValueNode& node = program.nodes[index];
  BoundValueNode& bound = nodes[index];
  if (bound.mapping) {
    if (bound.cachedDoc != docid) {
      auto [first, end] = bound.mapping->range(docid);
      bound.cachedDoc = docid;
      bound.valueStart = first;
      bound.valueEnd = end;
      bound.cachedPresent = first < end;
    }
    return bound.cachedPresent ? ValueResult::arrayValue(node.type, index, docid, score, bound.valueEnd - bound.valueStart)
        : ValueResult::missing(node.type);
  }
  if (!bound.column) return ValueResult::missing(node.type);
  seekColumn(index, docid);
  if (!bound.cachedPresent) return ValueResult::missing(node.type);
  if (valueArray(node.type)) {
    return ValueResult::arrayValue(node.type, index, docid, score,
                                   bound.valueEnd - bound.valueStart);
  }
  return decodeScalarColumnValue(
      node, bound.iterator->values().valueAt(bound.valueStart));
}

bool BoundValueProgram::columnHasValue(uint32_t index, int32_t docid) {
  BoundValueNode& bound = nodes[index];
  assert(!bound.mapping);
  if (!bound.column) return false;
  seekColumn(index, docid);
  return bound.cachedPresent;
}

ValueResult BoundValueProgram::evalShared(uint32_t index, const ValueNode& node,
                                         int32_t docid, float score) {
  ValueMemo& memo = *nodes[index].memo;
  uint32_t scoreBits = node.flags & ValueNode::READS_SCORE ? std::bit_cast<uint32_t>(score) : 0;
  if (memo.docid != docid || memo.scoreBits != scoreBits) {
    ValueResult result = node.function->evalPoint(*this, node, docid, score);
    memo.result = result;
    memo.docid = docid;
    memo.scoreBits = scoreBits;
  }
  return memo.result;
}

ValueResult BoundValueProgram::evalNode(uint32_t index, int32_t docid, float score) {
  const ValueNode& node = program.nodes[index];
  switch (node.kind) {
    case ValueNodeKind::MISSING: return ValueResult::missing(node.type);
    case ValueNodeKind::CONSTANT:
    case ValueNodeKind::VARIABLE: return evalConstant(index, docid, score);
    case ValueNodeKind::COLUMN: return evalColumn(index, docid, score);
    case ValueNodeKind::SCORE: return ValueResult::floating((double)score);
    case ValueNodeKind::DOCID: return ValueResult::integer(segment->base + docid);
    case ValueNodeKind::FUNCTION:
      if (node.flags & ValueNode::SHARED) return evalShared(index, node, docid, score);
      return node.function->evalPoint(*this, node, docid, score);
  }
  throw std::runtime_error("invalid ValueExpr node");
}

ValueResult BoundValueProgram::evalPoint(int32_t docid, float score) {
  return evalNode(program.rootNode, docid, score);
}

bool BoundValueProgram::compileFused(uint32_t index, std::span<uint8_t> seen,
                                     uint32_t& count) {
  if (seen[index]) return true;
  seen[index] = 1;
  const ValueNode& node = program.nodes[index];
  auto scalarColumn = [&](uint32_t child) {
    const ValueNode& column = program.nodes[child];
    return column.kind == ValueNodeKind::COLUMN && !valueArray(column.type)
        && column.type != ValueType::COLUMN_ONLY && nodes[child].column.has_value()
        && nodes[child].mapping == nullptr;
  };
  auto anyColumn = [&](uint32_t child) {
    const ValueNode& column = program.nodes[child];
    return column.kind == ValueNodeKind::COLUMN
        && column.type != ValueType::COLUMN_ONLY && nodes[child].column.has_value()
        && nodes[child].mapping == nullptr;
  };
  auto scalarConstant = [&](uint32_t child) {
    const ValueNode& constant = program.nodes[child];
    return (constant.kind == ValueNodeKind::CONSTANT
            || constant.kind == ValueNodeKind::VARIABLE)
        && !valueArray(constant.type);
  };
  auto add = [&](FusedValueStep::Kind kind) -> FusedValueStep& {
    FusedValueStep& step = fusedSteps[count++];
    step.kind = kind;
    step.opcode = node.opcode;
    step.node = index;
    return step;
  };
  auto geoOrigin = [&](const ValueNode& distance) {
    return geo::HaversinOrigin(numberOf(program.nodes[distance.children[1]]),
                               numberOf(program.nodes[distance.children[2]]));
  };
  auto decayParams = [&](FusedValueStep& step) {
    const ValueNode& origin = program.nodes[node.children[1]];
    step.decayOrigin = origin.type == ValueType::INT64
        ? ValueResult::integer(origin.intValue)
        : ValueResult::floating(origin.doubleValue);
    step.scale = numberOf(program.nodes[node.children[2]]);
    step.offset = node.childCount > 3
        ? numberOf(program.nodes[node.children[3]]) : 0.0;
  };
  switch (node.kind) {
    case ValueNodeKind::CONSTANT:
    case ValueNodeKind::VARIABLE:
      if (valueArray(node.type)) return false;
      fusedRegisters[index] = numberOf(node);
      return true;
    case ValueNodeKind::SCORE:
      add(FusedValueStep::Kind::SCORE);
      return true;
    case ValueNodeKind::COLUMN:
      if (!scalarColumn(index)) return false;
      add(FusedValueStep::Kind::COLUMN);
      return true;
    case ValueNodeKind::DOCID:
    case ValueNodeKind::MISSING:
      return false;
    case ValueNodeKind::FUNCTION:
      break;
  }
  switch (node.opcode) {
    case ValueOpcode::DEF: {
      if (node.childCount != 2 || valueArray(node.type)
          || !scalarColumn(node.children[0]) || !scalarConstant(node.children[1])) {
        return false;
      }
      compileFused(node.children[1], seen, count);
      FusedValueStep& step = add(FusedValueStep::Kind::DEF_COLUMN);
      step.a = node.children[0];
      step.b = node.children[1];
      return true;
    }
    case ValueOpcode::NEG:
    case ValueOpcode::ABS:
    case ValueOpcode::SQRT:
    case ValueOpcode::LOG:
    case ValueOpcode::LOG1P: {
      if (node.type != ValueType::DOUBLE || node.childCount != 1
          || !compileFused(node.children[0], seen, count)) {
        return false;
      }
      add(FusedValueStep::Kind::UNARY).a = node.children[0];
      return true;
    }
    case ValueOpcode::ADD:
    case ValueOpcode::SUB:
    case ValueOpcode::MUL:
    case ValueOpcode::DIV:
    case ValueOpcode::MIN:
    case ValueOpcode::MAX: {
      if (node.type != ValueType::DOUBLE || node.childCount != 2
          || !compileFused(node.children[0], seen, count)
          || !compileFused(node.children[1], seen, count)) {
        return false;
      }
      FusedValueStep& step = add(FusedValueStep::Kind::BINARY);
      step.a = node.children[0];
      step.b = node.children[1];
      return true;
    }
    case ValueOpcode::GEO_DISTANCE: {
      if (valueArray(node.type) || !scalarColumn(node.children[0])) return false;
      FusedValueStep& step = add(FusedValueStep::Kind::GEO_DISTANCE);
      step.a = node.children[0];
      step.origin = geoOrigin(node);
      return true;
    }
    case ValueOpcode::DECAY: {
      const ValueNode& input = program.nodes[node.children[0]];
      if (input.kind == ValueNodeKind::FUNCTION
          && input.opcode == ValueOpcode::GEO_DISTANCE
          && anyColumn(input.children[0])) {
        FusedValueStep& step = add(FusedValueStep::Kind::GEO_DECAY);
        step.a = input.children[0];
        step.origin = geoOrigin(input);
        decayParams(step);
        return true;
      }
      if (valueArray(input.type) || !compileFused(node.children[0], seen, count)) {
        return false;
      }
      bool integerInput = input.type == ValueType::INT64;
      if (integerInput && input.kind != ValueNodeKind::COLUMN) return false;
      FusedValueStep& step = add(FusedValueStep::Kind::DECAY);
      step.a = node.children[0];
      step.integerInput = integerInput;
      decayParams(step);
      return true;
    }
    default:
      return false;
  }
}

bool BoundValueProgram::prepareFused(MemPool& pool, bool sequential) {
  if (disableFusedForTests || program.root().type != ValueType::DOUBLE) return false;
  fusedSteps = pool.make_span<FusedValueStep>(program.nodes.size());
  fusedRegisters = pool.make_span<double>(program.nodes.size());
  fusedRaw = pool.make_span<int64_t>(program.nodes.size());
  auto seen = pool.make_span<uint8_t>(program.nodes.size());
  std::fill(seen.begin(), seen.end(), (uint8_t)0);
  uint32_t count = 0;
  if (!compileFused(program.rootNode, seen, count)) {
    fusedSteps = {};
    return false;
  }
  fusedSteps = fusedSteps.first(count);
  fusedSequential = sequential;
  fusedProgramsForTests.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool BoundValueProgram::positionFused(uint32_t index, int32_t docid,
                                      int64_t& start, int64_t& end) {
  BoundValueNode& bound = nodes[index];
  if (!fusedSequential) {
    seekColumn(index, docid);
    start = bound.valueStart;
    end = bound.valueEnd;
    return bound.cachedPresent;
  }
  // After a doc without a value the iterator rests on the next one that has
  // one. Only a request that goes back restarts it: a restart drops the
  // decoded frame.
  if (docid < bound.bulkLastDoc) {
    bound.bulkIterator.reset();
    bound.bulkIterator.emplace(*bound.column);
  }
  bound.bulkLastDoc = docid;
  int32_t found = bound.bulkIterator->docId();
  if (found < docid) found = bound.bulkIterator->advance(docid);
  if (found != docid) return false;
  start = bound.bulkIterator->rank();
  end = start + 1;
  if (program.nodes[index].columnMultiValued && bound.column->multiValued()) {
    auto range = bound.column->getStartEndValueRank(start);
    start = range.first;
    end = range.second;
  }
  return true;
}

int64_t BoundValueProgram::fusedValueAt(uint32_t index, int64_t rank) {
  BoundValueNode& bound = nodes[index];
  return fusedSequential ? bound.bulkIterator->values().valueAt(rank)
                         : bound.iterator->values().valueAt(rank);
}

bool BoundValueProgram::evalFused(int32_t docid, float score, double& out) {
  double* registers = fusedRegisters.data();
  auto readColumn = [&](uint32_t column, double& value) {
    int64_t start;
    int64_t end;
    if (!positionFused(column, docid, start, end)) return false;
    int64_t raw = fusedValueAt(column, start);
    ValueResult decoded = decodeScalarColumnValue(program.nodes[column], raw);
    if (!decoded.valid) return false;
    fusedRaw[column] = raw;
    value = decoded.type == ValueType::DOUBLE ? decoded.doubleValue : (double)decoded.intValue;
    return true;
  };
  for (const FusedValueStep& step : fusedSteps) {
    double value = 0.0;
    switch (step.kind) {
      case FusedValueStep::Kind::SCORE:
        value = (double)score;
        break;
      case FusedValueStep::Kind::COLUMN:
        if (!readColumn(step.node, value)) return false;
        break;
      case FusedValueStep::Kind::DEF_COLUMN:
        if (!readColumn(step.a, value)) value = registers[step.b];
        break;
      case FusedValueStep::Kind::UNARY: {
        double input = registers[step.a];
        switch (step.opcode) {
          case ValueOpcode::NEG: value = -input; break;
          case ValueOpcode::ABS: value = std::abs(input); break;
          case ValueOpcode::SQRT: value = std::sqrt(input); break;
          case ValueOpcode::LOG: value = std::log(input); break;
          case ValueOpcode::LOG1P: value = std::log1p(input); break;
          default: std::unreachable();
        }
        if (!std::isfinite(value)) return false;
        break;
      }
      case FusedValueStep::Kind::BINARY: {
        double a = registers[step.a];
        double b = registers[step.b];
        switch (step.opcode) {
          case ValueOpcode::ADD: value = a + b; break;
          case ValueOpcode::SUB: value = a - b; break;
          case ValueOpcode::MUL: value = a * b; break;
          case ValueOpcode::DIV:
            if (b == 0.0) return false;
            value = a / b;
            break;
          case ValueOpcode::MIN: value = std::min(a, b); break;
          case ValueOpcode::MAX: value = std::max(a, b); break;
          default: std::unreachable();
        }
        if (!std::isfinite(value)) return false;
        break;
      }
      case FusedValueStep::Kind::GEO_DISTANCE: {
        int64_t start;
        int64_t end;
        if (!positionFused(step.a, docid, start, end)) return false;
        value = geoMetersFrom(step.origin, fusedValueAt(step.a, start));
        break;
      }
      case FusedValueStep::Kind::GEO_DECAY: {
        int64_t start;
        int64_t end;
        if (!positionFused(step.a, docid, start, end) || start == end) {
          value = 1.0;
          break;
        }
        double closest = std::numeric_limits<double>::infinity();
        for (int64_t rank = start; rank < end; rank++) {
          closest = std::min(closest, decayDistance(
              ValueResult::floating(geoMetersFrom(step.origin, fusedValueAt(step.a, rank))),
              step.decayOrigin, step.offset));
        }
        value = decayScore(program.nodes[step.node], closest, step.scale);
        break;
      }
      case FusedValueStep::Kind::DECAY: {
        ValueResult input = step.integerInput
            ? ValueResult::integer(fusedRaw[step.a])
            : ValueResult::floating(registers[step.a]);
        value = decayScore(program.nodes[step.node],
                           decayDistance(input, step.decayOrigin, step.offset),
                           step.scale);
        break;
      }
    }
    registers[step.node] = value;
  }
  out = registers[program.rootNode];
  return true;
}

ValueResult BoundValueProgram::evalColumnSequential(
    uint32_t index, int32_t docid, float score) {
  unused(score);
  const ValueNode& node = program.nodes[index];
  assert(!valueArray(node.type));
  int64_t raw;
  if (!readColumnSequential(index, docid, raw)) {
    return ValueResult::missing(node.type);
  }
  return decodeScalarColumnValue(node, raw);
}

bool BoundValueProgram::readColumnSequential(
    uint32_t index, int32_t docid, int64_t& raw) {
  BoundValueNode& bound = nodes[index];
  if (!bound.column) return false;
  if (docid < bound.bulkLastDoc) {
    bound.bulkIterator.reset();
    bound.bulkIterator.emplace(*bound.column);
  }
  bound.bulkLastDoc = docid;
  int32_t found = bound.bulkIterator->docId();
  if (found < docid) found = bound.bulkIterator->advance(docid);
  if (found != docid) return false;
  raw = bound.bulkIterator->values().valueAt(bound.bulkIterator->rank());
  return true;
}

ValueResult BoundValueProgram::evalSingleValue(uint32_t index, int32_t docid,
                                               float score, bool sequential) {
  const ValueNode& node = program.nodes[index];
  uint32_t column = nodes[index].singleValueColumn;
  assert(column != UINT32_MAX);
  int64_t raw;
  if (sequential) {
    if (!readColumnSequential(column, docid, raw)) return ValueResult::missing(node.type);
  } else {
    if (!evalColumn(column, docid, score).valid) return ValueResult::missing(node.type);
    BoundValueNode& bound = nodes[column];
    raw = bound.iterator->values().valueAt(bound.valueStart);
  }
  return reduceSingleValue(node, program.nodes[column], raw, docid);
}

ValueResult BoundValueProgram::evalSequentialPoint(int32_t docid,
                                                   float score) {
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::COLUMN && !valueArray(root.type)) {
    return evalColumnSequential(program.rootNode, docid, score);
  }
  if (!nodes.empty() && nodes[program.rootNode].singleValueColumn != UINT32_MAX) {
    return evalSingleValue(program.rootNode, docid, score, true);
  }
  return evalPoint(docid, score);
}

bool BoundValueProgram::evalSequentialInt64(int32_t docid, int64_t& value) {
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::COLUMN && root.type == ValueType::INT64) {
    return readColumnSequential(program.rootNode, docid, value);
  }
  // An integer sum, min or max of one integer is that integer.
  if (root.type == ValueType::INT64 && !nodes.empty()
      && nodes[program.rootNode].singleValueColumn != UINT32_MAX) {
    return readColumnSequential(nodes[program.rootNode].singleValueColumn, docid, value);
  }
  ValueResult result = evalSequentialPoint(docid, 0.0f);
  if (!result.valid) return false;
  value = result.intValue;
  return true;
}

bool BoundValueProgram::evalSequentialDouble(int32_t docid, double& value) {
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::COLUMN && root.type == ValueType::DOUBLE) {
    int64_t raw;
    if (!readColumnSequential(program.rootNode, docid, raw)) return false;
    if (root.columnType == FieldType::FLOAT) {
      value = (double)sortableInt32ToFloat((int32_t)raw);
    } else {
      value = sortableInt64ToDouble(raw);
    }
    return !std::isnan(value);
  }
  ValueResult result = evalSequentialPoint(docid, 0.0f);
  if (!result.valid) return false;
  value = result.doubleValue;
  return true;
}

void BoundValueProgram::evalColumnBatch(
    uint32_t index, std::span<const int32_t> docids,
    std::span<ValueResult> results) {
  for (size_t i = 0; i < docids.size(); i++) {
    results[i] = evalColumnSequential(index, docids[i], 0.0f);
  }
}

void BoundValueProgram::evalScalarBatch(
    std::span<const int32_t> docids,
    std::span<ScalarValueResult> results) {
  if (results.size() != docids.size()) {
    throw std::runtime_error("ValueExpr scalar batch spans have different lengths");
  }
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::COLUMN && !valueArray(root.type)) {
    if (root.type == ValueType::DOUBLE) {
      for (size_t i = 0; i < docids.size(); i++) {
        double value;
        results[i] = evalSequentialDouble(docids[i], value)
            ? ScalarValueResult::floating(value) : ScalarValueResult{};
      }
    } else {
      for (size_t i = 0; i < docids.size(); i++) {
        int64_t value;
        results[i] = evalSequentialInt64(docids[i], value)
            ? ScalarValueResult::integer(value) : ScalarValueResult{};
      }
    }
    return;
  }
  for (size_t i = 0; i < docids.size(); i++) {
    ValueResult value = evalSequentialPoint(docids[i], 0.0f);
    if (!value.valid) {
      results[i] = ScalarValueResult{};
    } else if (root.type == ValueType::DOUBLE) {
      results[i] = ScalarValueResult::floating(value.doubleValue);
    } else {
      results[i] = ScalarValueResult::integer(value.intValue);
    }
  }
}

void BoundValueProgram::evalBatch(std::span<const int32_t> docids,
                                  std::span<const float> scores,
                                  std::span<ValueResult> results) {
  if (results.size() != docids.size() || (!scores.empty() && scores.size() != docids.size())) {
    throw std::runtime_error("ValueExpr batch spans have different lengths");
  }
  const ValueNode& root = program.root();
  if (root.kind == ValueNodeKind::COLUMN && !valueArray(root.type)) {
    evalColumnBatch(program.rootNode, docids, results);
    return;
  }
  if (root.kind == ValueNodeKind::FUNCTION) {
    root.function->evalBatch(*this, root, docids, scores, results);
    return;
  }
  for (size_t i = 0; i < docids.size(); i++) {
    results[i] = evalNode(program.rootNode, docids[i], scores.empty() ? 0.0f : scores[i]);
  }
}

ValueResult BoundValueProgram::evalArrayElement(const ValueArrayRef& array, int64_t element) {
  const ValueNode& node = program.nodes[array.node];
  if (element < 0 || element >= array.size) throw ValueEvaluationError("ValueExpr array index out of range");
  if (node.kind == ValueNodeKind::CONSTANT || node.kind == ValueNodeKind::VARIABLE) {
    if (node.type == ValueType::INT64_ARRAY) {
      return ValueResult::integer(program.intArrays[node.arrayOffset + element]);
    }
    return ValueResult::floating(program.doubleArrays[node.arrayOffset + element]);
  }
  if (node.kind == ValueNodeKind::COLUMN) {
    BoundValueNode& bound = nodes[array.node];
    (void)evalColumn(array.node, array.docid, array.score);
    // A small family uses points; a long contiguous value run amortizes a
    // codec frame. The choice depends on values consumed, not owner density.
    int64_t raw = node.source && array.size >= NumColumnFormat::BULK_SIZE
        ? bound.bulkIterator->values().valueAt(bound.valueStart + element)
        : bound.iterator->values().valueAt(bound.valueStart + element);
    if (node.columnType == FieldType::FLOAT) {
      double decoded = (double)sortableInt32ToFloat((int32_t)raw);
      if (std::isnan(decoded)) return ValueResult::missing(valueScalarType(node.type));
      return ValueResult::floating(decoded);
    }
    if (node.columnType == FieldType::DOUBLE) {
      double decoded = sortableInt64ToDouble(raw);
      if (std::isnan(decoded)) return ValueResult::missing(valueScalarType(node.type));
      return ValueResult::floating(decoded);
    }
    return ValueResult::integer(raw);
  }
  if (node.kind == ValueNodeKind::FUNCTION) {
    return node.function->evalElement(*this, node, array, element);
  }
  throw std::runtime_error("scalar ValueExpr node used as an array");
}

int64_t BoundValueProgram::arraySize(uint32_t index, int32_t docid, float score) {
  ValueResult result = evalNode(index, docid, score);
  return result.valid && valueArray(result.type) ? result.array.size : 0;
}

} // namespace luxir
