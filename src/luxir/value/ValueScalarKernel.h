// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "luxir/util/NumericUtils.h"
#include "luxir/value/ValueExpr.h"

namespace luxir::valuefn {

// Share the multiply-subtract across point, bounds, and block evaluation.
double linearDecayScore(double ratio, double coefficient);

namespace {

// Keep each evaluator's kernels local so its compiler can specialize them
// for the types and opcodes used by its own callers.
template <class Result = ValueResult>
Result decodeScalarColumnValue(const ValueNode& node, int64_t raw) {
  auto missing = [&] {
    if constexpr (std::is_same_v<Result, ValueResult>) return ValueResult::missing(node.type);
    else return ScalarValueResult{};
  };
  if (node.columnType == FieldType::FLOAT) {
    double decoded = (double)sortableInt32ToFloat((int32_t)raw);
    return std::isnan(decoded) ? missing() : Result::floating(decoded);
  }
  if (node.columnType == FieldType::DOUBLE) {
    double decoded = sortableInt64ToDouble(raw);
    return std::isnan(decoded) ? missing() : Result::floating(decoded);
  }
  return Result::integer(raw);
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

inline bool comparisonOpcode(ValueOpcode opcode) {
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

enum class DecayShape : uint8_t { GAUSS, EXP, LINEAR };

// A decay node keeps its shape in intValue and its precomputed coefficient
// (1 - decay for linear, ln(decay) otherwise) in doubleValue.

inline double decayDistance(const ValueResult& value, const ValueResult& origin, double offset) {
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

inline double decayScore(const ValueNode& node, double distance, double scale) {
  double ratio = distance / scale;
  switch ((DecayShape)node.intValue) {
    case DecayShape::GAUSS: return std::exp(node.doubleValue * (ratio * ratio));
    case DecayShape::EXP: return std::exp(node.doubleValue * ratio);
    case DecayShape::LINEAR: return linearDecayScore(ratio, node.doubleValue);
  }
  std::unreachable();
}

} // namespace
} // namespace luxir::valuefn
