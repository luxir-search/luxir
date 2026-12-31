// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>

#include <boost/container/small_vector.hpp>

#include "luxir/codec/NumColumn.h"
#include "luxir/value/ValueExpr.h"
#include "luxir/value/ValueFunctionSupport.h"
#include "luxir/value/ValueScalarKernel.h"

namespace luxir {

using namespace valuefn;

namespace {

ScalarValueResult scalarValue(const ValueResult& value, ValueType type) {
  if (!value.valid) return {};
  return type == ValueType::DOUBLE ? ScalarValueResult::floating(value.doubleValue)
                                  : ScalarValueResult::integer(value.intValue);
}

ValueResult valueResult(const ScalarValueResult& value, ValueType type) {
  if (!value.valid) return ValueResult::missing(type);
  return type == ValueType::DOUBLE ? ValueResult::floating(value.doubleValue)
                                  : ValueResult::integer(value.intValue);
}

bool scalarBatchNode(const ValueProgram& program, const ValueNode& node) {
  if (valueArray(node.type) || node.type == ValueType::COLUMN_ONLY) return false;
  if (node.kind != ValueNodeKind::FUNCTION) return true;
  switch (node.opcode) {
    case ValueOpcode::ADD:
    case ValueOpcode::SUB:
    case ValueOpcode::MUL:
    case ValueOpcode::DIV:
    case ValueOpcode::NEG:
    case ValueOpcode::ABS:
    case ValueOpcode::LOG1P:
    case ValueOpcode::DECAY:
      return true;
    case ValueOpcode::MIN:
    case ValueOpcode::MAX:
      return node.childCount == 2;
    case ValueOpcode::DEF: {
      // The fallback still has no per-document work or errors when the first
      // operand supplies a value. Leave a lazy expression to the point path.
      ValueNodeKind fallback = program.nodes[node.children[1]].kind;
      return fallback == ValueNodeKind::CONSTANT || fallback == ValueNodeKind::VARIABLE
          || fallback == ValueNodeKind::MISSING;
    }
    default:
      return false;
  }
}

ScalarKernelValue<int64_t> scalarKernelValue(const ScalarValueResult& value, ValueType type) {
  if (!value.valid) return {};
  return type == ValueType::DOUBLE ? floatingKernelValue<int64_t>(value.doubleValue)
                                  : integerKernelValue(value.intValue);
}

template <ValueOpcode Opcode>
void evalScalarOperation(const ValueNode& node, std::span<const int32_t> docids,
                         std::span<ScalarValueResult> out,
                         std::span<const ScalarValueResult> left, ValueType leftType,
                         std::span<const ScalarValueResult> right, ValueType rightType) {
  for (size_t i = 0; i < out.size(); i++) {
    auto a = scalarKernelValue(left[i], leftType);
    ScalarKernelValue<int64_t> result;
    if constexpr (Opcode == ValueOpcode::DEF) {
      auto value = a.valid ? a : scalarKernelValue(right[i], rightType);
      result = value.valid && node.type == ValueType::DOUBLE
          ? floatingKernelValue<int64_t>(kernelDouble(value)) : value;
    } else if constexpr (Opcode == ValueOpcode::LOG1P) {
      if (a.valid) {
        double value = std::log1p(kernelDouble(a));
        result = std::isfinite(value) ? floatingKernelValue<int64_t>(value)
            : failedKernelValue<int64_t>(ScalarKernelFailure::NON_FINITE, true);
      }
    } else if constexpr (Opcode == ValueOpcode::ABS || Opcode == ValueOpcode::NEG) {
      result = evalUnaryKernel(Opcode, a, node.type == ValueType::DOUBLE);
    } else {
      result = evalBinaryKernel(Opcode, a, scalarKernelValue(right[i], rightType),
                                node.type == ValueType::DOUBLE);
    }
    if (result.failure == ScalarKernelFailure::INTEGER_OVERFLOW) {
      runtimeInvalid(node, docids[i], "overflowed int64");
    }
    if (result.failure == ScalarKernelFailure::NON_FINITE) {
      runtimeInvalid(node, docids[i], "produced NaN or infinity");
    }
    out[i] = !result.valid ? ScalarValueResult{}
        : node.type == ValueType::DOUBLE ? ScalarValueResult::floating(result.doubleValue)
                                        : ScalarValueResult::integer(result.intValue);
  }
}

} // namespace

bool BoundValueProgram::prepareScalarBatch(uint32_t root) {
  if (pool == nullptr || (program.nodes[root].flags & ValueNode::READS_SCORE)) return false;
  if (scalarBatch == nullptr) scalarBatch = pool->make<ScalarBatch>();
  if (scalarBatch->root == root) return !scalarBatch->order.empty();
  scalarBatch->root = root;
  scalarBatch->order = {};
  bool supported = true;
  boost::container::small_vector<uint32_t, 16> order;
  program.walkNodes(root, [&](uint32_t index) {
    const auto& node = program.nodes[index];
    // Reordering across documents is safe only when the operation cannot
    // throw. The point path retains the first failing document otherwise.
    supported &= scalarBatchNode(program, node)
        && (node.kind != ValueNodeKind::FUNCTION
            || bounded(nodes[index].bounds) || nodes[index].bounds.alwaysMissing);
    order.push_back(index);
  });
  if (!supported) return false;
  if (scalarBatch->values.empty() && order.size() > 1) {
    scalarBatch->values = pool->make_span<ScalarValueResult>(
        program.nodes.size() * SCALAR_BLOCK_SIZE);
  }
  scalarBatch->order = pool->copy_span(std::span(order.data(), order.size()));
  return true;
}

[[gnu::noinline]] void BoundValueProgram::evalScalarBlock(
    std::span<const int32_t> docids, std::span<ScalarValueResult> results) {
  // The forward decoder pays for a whole value frame. A widely spread
  // batch uses points, even when the preceding batch was dense.
  bool forward = docids.size() > 1
      && (int64_t)docids.back() - docids.front() + 1
          <= NumColumn::MAX_DOCS_PER_VALUE * (int64_t)docids.size();
  auto lanes = [&](uint32_t index) {
    return index == scalarBatch->root ? results
        : scalarBatch->values.subspan(index * SCALAR_BLOCK_SIZE, docids.size());
  };
  for (uint32_t index : scalarBatch->order) {
    const ValueNode& node = program.nodes[index];
    auto out = lanes(index);
    switch (node.kind) {
      case ValueNodeKind::COLUMN:
        evalScalarColumnBlock(index, docids, out, forward);
        break;
      case ValueNodeKind::SCORE:
        std::unreachable();
      case ValueNodeKind::DOCID:
        for (size_t i = 0; i < docids.size(); i++) {
          out[i] = ScalarValueResult::integer(segment->base + docids[i]);
        }
        break;
      case ValueNodeKind::CONSTANT:
      case ValueNodeKind::VARIABLE:
      case ValueNodeKind::MISSING:
        std::ranges::fill(out, scalarValue(evalNode(index, 0, 0.0f), node.type));
        break;
      case ValueNodeKind::FUNCTION: {
        auto apply = [&]<ValueOpcode Opcode>() {
          uint32_t left = node.children[0];
          uint32_t right = node.children[1];
          evalScalarOperation<Opcode>(node, docids, out, lanes(left),
              program.nodes[left].type, lanes(right), program.nodes[right].type);
        };
        switch (node.opcode) {
          case ValueOpcode::ADD: apply.operator()<ValueOpcode::ADD>(); break;
          case ValueOpcode::SUB: apply.operator()<ValueOpcode::SUB>(); break;
          case ValueOpcode::MUL: apply.operator()<ValueOpcode::MUL>(); break;
          case ValueOpcode::DIV: apply.operator()<ValueOpcode::DIV>(); break;
          case ValueOpcode::MIN: apply.operator()<ValueOpcode::MIN>(); break;
          case ValueOpcode::MAX: apply.operator()<ValueOpcode::MAX>(); break;
          case ValueOpcode::NEG: apply.operator()<ValueOpcode::NEG>(); break;
          case ValueOpcode::ABS: apply.operator()<ValueOpcode::ABS>(); break;
          case ValueOpcode::DEF: apply.operator()<ValueOpcode::DEF>(); break;
          case ValueOpcode::LOG1P: apply.operator()<ValueOpcode::LOG1P>(); break;
          case ValueOpcode::DECAY: {
            uint32_t input = node.children[0];
            auto values = lanes(input);
            ValueType type = program.nodes[input].type;
            ValueResult origin = evalConstant(node.children[1], 0, 0.0f);
            double scale = numberOf(program.nodes[node.children[2]]);
            double offset = node.childCount > 3 ? numberOf(program.nodes[node.children[3]]) : 0.0;
            double missing = node.childCount > 5 ? numberOf(program.nodes[node.children[5]]) : 1.0;
            for (size_t i = 0; i < out.size(); i++) {
              auto value = valueResult(values[i], type);
              double score = value.valid
                  ? decayScore(node, decayDistance(value, origin, offset), scale) : missing;
              out[i] = ScalarValueResult::floating(score);
            }
            break;
          }
          default: std::unreachable();
        }
        break;
      }
    }
  }
}

void BoundValueProgram::evalScalarBatch(
    uint32_t root, std::span<const int32_t> docids, std::span<ScalarValueResult> results) {
  if (results.size() != docids.size()) {
    throw std::runtime_error("ValueExpr scalar batch spans have different lengths");
  }
  ValueType type = program.nodes[root].type;
  if (prepareScalarBatch(root)) {
    for (size_t i = 0; i < docids.size(); i += SCALAR_BLOCK_SIZE) {
      size_t n = std::min(SCALAR_BLOCK_SIZE, docids.size() - i);
      evalScalarBlock(docids.subspan(i, n), results.subspan(i, n));
    }
    return;
  }
  for (size_t i = 0; i < docids.size(); i++) {
    auto point = root == program.rootNode ? evalSequentialPoint(docids[i], 0.0f)
                                         : evalNode(root, docids[i], 0.0f);
    results[i] = scalarValue(point, type);
  }
}

void BoundValueProgram::evalScalarBatch(
    std::span<const int32_t> docids, std::span<ScalarValueResult> results) {
  evalScalarBatch(program.rootNode, docids, results);
}

void BoundValueProgram::evalBatch(std::span<const int32_t> docids,
                                  std::span<const float> scores,
                                  std::span<ValueResult> results) {
  if (results.size() != docids.size() || (!scores.empty() && scores.size() != docids.size())) {
    throw std::runtime_error("ValueExpr batch spans have different lengths");
  }
  const ValueNode& root = program.root();
  if (prepareScalarBatch(program.rootNode)) {
    std::array<ScalarValueResult, SCALAR_BLOCK_SIZE> block;
    for (size_t i = 0; i < docids.size(); i += block.size()) {
      size_t n = std::min(block.size(), docids.size() - i);
      evalScalarBlock(docids.subspan(i, n), std::span(block).first(n));
      for (size_t j = 0; j < n; j++) results[i + j] = valueResult(block[j], root.type);
    }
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

} // namespace luxir
