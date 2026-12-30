// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/value/PluginValueFunction.h"

#include <algorithm>
#include <array>

#include <fmt/format.h>

#include "luxir/query/FieldResolver.h"
#include "luxir/util/ApiError.h"
#include "luxir/value/AggregateFunctionRegistry.h"
#include "luxir/value/ValueExpr.h"
#include "luxir/value/ValueLex.h"

namespace luxir {

namespace {

// Names the value language reads itself, which no function may take.
constexpr std::array<std::string_view, 10> RESERVED = {"col", "let", "ln", "score", "_score", "_score_", "_docid_",
                                                       "_missing_", "_typos_", "_spacing_"};

// The node's binding: the evaluator passes a node of its own program.
PluginValueBinding& binding(BoundValueProgram& program, const ValueNode& node) {
  size_t index = (size_t)(&node - program.program.nodes.data());
  return *program.nodes[index].plugin;
}

ValueResult evalPluginPoint(BoundValueProgram& program, const ValueNode& node, int32_t docid, float score) {
  (void)score;
  return binding(program, node).evalPoint(docid);
}

void evalPluginBatch(BoundValueProgram& program, const ValueNode& node, std::span<const int32_t> docids,
                     std::span<const float> scores, std::span<ValueResult> results) {
  (void)scores;
  binding(program, node).evalBatch(docids, results);
}

// Only reached through ValueFunction::bounds without a binding (the bound
// program asks the binding itself).
ValueBounds pluginBounds(const ValueNode& node, std::span<const ValueBounds> args) {
  (void)args;
  return ValueBounds::unbounded(node.type, true);
}

ValueFunction callRow() {
  ValueFunction row;
  row.evalPoint = evalPluginPoint;
  row.evalBatch = evalPluginBatch;
  row.boundsPropagate = pluginBounds;
  row.natures = NaturePolicy::RAW;
  row.pure = false;  // reads the document: never folded as a constant
  return row;
}

std::string argumentsText(size_t min, size_t max) {
  if (min == max) return fmt::format("{} argument{}", min, min == 1 ? "" : "s");
  return fmt::format("{} to {} arguments", min, max);
}

}  // namespace

const ValueCallArg& ValueCallContext::arg(size_t i) const {
  if (i >= args.size()) fail(fmt::format("{}() argument {} is missing", name, i + 1));
  return args[i];
}

void ValueCallContext::fail(std::string_view message) const { throw ValueCallError(std::string(message)); }

void ValueCallContext::note(std::string text) const { fields.note(std::move(text)); }

void ValueCallContext::arity(size_t min, size_t max) const {
  if (args.size() >= min && args.size() <= max) return;
  fail(fmt::format("{}() takes {}, got {}", name, argumentsText(min, max), args.size()));
}

const ResolvedFieldHandle& ValueCallContext::field(size_t i) const {
  const ValueCallArg& a = arg(i);
  if (a.kind == ValueCallArg::Kind::NUMBER || !a.variable.empty()) {
    fail(fmt::format("{}() argument {} must be a field name", name, i + 1));
  }
  try {
    const ResolvedFieldHandle& target = fields.resolve(a.text, fieldOp, opName);
    if (target.path != fields.path()) {
      fail(fmt::format("{}() argument {}: descendant field '{}' is not supported", name, i + 1, a.text));
    }
    return target;
  } catch (const RequestError& e) {
    fail(fmt::format("{}() argument {}: {}", name, i + 1, e.what()));
  }
}

double ValueCallContext::number(size_t i) const {
  const ValueCallArg& a = arg(i);
  if (a.kind != ValueCallArg::Kind::NUMBER) {
    fail(fmt::format("{}() argument {} must be a number or numeric $variable", name, i + 1));
  }
  return a.doubleValue;
}

int64_t ValueCallContext::integer(size_t i) const {
  const ValueCallArg& a = arg(i);
  if (a.kind != ValueCallArg::Kind::NUMBER || !a.integer) {
    fail(fmt::format("{}() argument {} must be an integer or integer $variable", name, i + 1));
  }
  return a.intValue;
}

std::string_view ValueCallContext::string(size_t i) const {
  const ValueCallArg& a = arg(i);
  if (a.kind != ValueCallArg::Kind::STRING) {
    fail(fmt::format("{}() argument {} must be a quoted string or string $variable", name, i + 1));
  }
  return a.text;
}

const ValueFunction& engineValueFunction() {
  static const ValueFunction row = callRow();
  return row;
}

PluginValueFunctionRegistry& PluginValueFunctionRegistry::global() {
  static PluginValueFunctionRegistry instance;
  return instance;
}

void PluginValueFunctionRegistry::add(std::string name, std::unique_ptr<const PluginValueFunction> function) {
  if (isFrozen) {
    throw std::logic_error("value function registry is frozen; value functions must be added during startup");
  }
  if (name.empty()) throw std::invalid_argument("value function name must not be empty");
  for (char c : name) {
    if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')) {
      throw std::invalid_argument("invalid value function name '" + name + "'; use [a-z0-9_]+");
    }
  }
  if (value::lex::digit(name[0])) {
    throw std::invalid_argument("invalid value function name '" + name + "'; it must not start with a digit");
  }
  if (std::ranges::find(RESERVED, std::string_view(name)) != RESERVED.end()
      || ValueFunctionRegistry::findBuiltin(name) != nullptr || AggregateFunctionRegistry::find(name) != nullptr) {
    throw std::invalid_argument("value function '" + name + "' is a name of the value language");
  }
  if (!function) throw std::invalid_argument("value function '" + name + "' is null");
  if (rows.contains(name)) throw std::invalid_argument("duplicate value function '" + name + "'");
  auto [it, added] = rows.emplace(std::move(name), Row{std::move(function), callRow()});
  ValueFunction& row = it->second.row;
  row.name = it->first;
  row.maxArity = VALUE_MAX_ARITY;
  row.plugin = it->second.function.get();
}

const ValueFunction* PluginValueFunctionRegistry::find(std::string_view name) const {
  auto it = rows.find(name);
  return it == rows.end() ? nullptr : &it->second.row;
}

std::vector<std::string> PluginValueFunctionRegistry::names() const {
  std::vector<std::string> out;
  for (const auto& [name, row] : rows) out.push_back(name);
  return out;
}

}  // namespace luxir
