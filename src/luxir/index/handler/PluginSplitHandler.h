// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include "luxir/index/Inverter.h"
#include "luxir/schema/FieldTypeRegistry.h"
#include "luxir/schema/ValCoerce.h"

namespace luxir::handler {

// The branch of a field with a plugin field type that hands each value to the
// type and indexes what it splits the value into into the outputs' handlers.
// It holds no data: the outputs' handlers flush their own fields. Only fields
// that name a plugin type have one, chosen when the input handler is built.
class PluginSplitHandler final : public Inverter::IndexHandler {
  std::shared_ptr<const PluginField> owner;  // the schema's, which the inverter pins
  const PluginField& plugin;
  std::vector<FieldType*> outputTypes;
  std::vector<Inverter::IndexHandler*> outputs;  // parallel to the type's outputs
  std::optional<OutputSink> sink;
  std::vector<std::string_view> terms;
  std::vector<int32_t> positions;

public:
  PluginSplitHandler(Inverter& inverter, std::string_view fieldName, const std::shared_ptr<FieldType>& fieldType,
                     SpaceOrdinal space, std::shared_ptr<const PluginField> owner, std::vector<FieldType*> outputTypes,
                     std::vector<Inverter::IndexHandler*> outputs)
      : IndexHandler(PackedTerm(inverter.pool, fieldName), fieldType, space), owner(std::move(owner)), plugin(*this->owner),
        outputTypes(std::move(outputTypes)), outputs(std::move(outputs)) {
    if (plugin.registered) sink.emplace(*plugin.registered, this->outputTypes);
  }

  void index(Inverter& inverter, std::string_view val) override { index(inverter, coerce::scalarVal(val)); }
  void index(Inverter& inverter, std::span<const std::string_view> vals) override {
    index(inverter, coerce::scalarVal(api::ArrStr{.v = vals}));
  }
  void index(Inverter& inverter, int64_t val) override { index(inverter, coerce::scalarVal(val)); }
  void index(Inverter& inverter, std::span<const int64_t> vals) override {
    index(inverter, coerce::scalarVal(api::ArrInt{.v = vals}));
  }

  // The type splits the whole value first; the outputs receive their values
  // only once it returned, so a rejected value leaves no trace.
  void index(Inverter& inverter, const IndexVal& val) override {
    if (val.isNull()) return;
    std::string_view field(fieldName);
    if (!sink) {
      throw DocumentError(fmt::format("Field '{}': {}", field, plugin.unavailable), "unavailable_field_type");
    }
    sink->clear();
    std::optional<std::string> malformed;
    std::string code = "invalid_value";
    try {
      plugin.registered->type->index(val, *sink);
    } catch (const DocumentError& e) {
      malformed = e.what();
      code = e.code;
    } catch (const RequestError& e) {
      malformed = e.what();
    } catch (const std::invalid_argument& e) {
      malformed = e.what();
    } catch (const ApiError&) {
      throw;  // resource limits and the like are the request's
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      // A fault of the type (or a misuse of the sink), not a bad value, so
      // ignore_malformed does not hide it; it still fails only this document.
      throw DocumentError(fmt::format("Field '{}': field type '{}' failed to index the value: {}", field,
                                      plugin.typeName, e.what()), "field_type_error");
    }
    if (malformed) {
      if (plugin.ignoreMalformed) return;
      throw DocumentError(fmt::format("Field '{}': cannot read {} value: {}", field, plugin.typeName, *malformed),
                          std::move(code));
    }
    auto slots = sink->slots();
    for (size_t i = 0; i < slots.size(); i++) {
      const auto& slot = slots[i];
      if (slot.empty()) continue;
      try {
        if (!slot.points.empty()) {
          outputs[i]->index(inverter, std::span<const GeoPoint>(slot.points));
        } else if (!slot.tokens.empty()) {
          terms.clear();
          positions.clear();
          for (const auto& token : slot.tokens) {
            terms.push_back(token.term);
            positions.push_back(token.position);
          }
          outputs[i]->indexTokens(inverter, terms, positions);
        } else if (slot.values.size() == 1) {
          outputs[i]->index(inverter, slot.values[0]);
        } else {
          outputs[i]->index(inverter, coerce::scalarVal(api::ArrVal{.v = slot.values}));
        }
      } catch (const DocumentError& e) {
        throw DocumentError(fmt::format("Field '{}' output '{}': {}", field, plugin.outputs[i], e.what()), e.code);
      } catch (const RequestError& e) {
        throw RequestError(fmt::format("Field '{}' output '{}': {}", field, plugin.outputs[i], e.what()), e.code);
      }
    }
    accountExtraRam(inverter, sink->retainedBytes() + terms.capacity() * sizeof(std::string_view) +
                              positions.capacity() * sizeof(int32_t));
  }

  void flush(Inverter& inverter) override { unused(inverter); }
};

}  // namespace luxir::handler
