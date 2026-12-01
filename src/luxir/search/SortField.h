// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/search/FieldComparator.h"
#include "luxir/search/IndexReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/log.h"
#include <atomic>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace luxir {

class ValueProgram;

enum class StringSortMode : uint8_t {
    DEFAULT,
    GLOBAL,
    SEGMENT
};

class SortField {
public:
    enum SortOrder {
        ASC,
        DESC
    };
    
private:
    std::string fieldName;
    SortOrder order;
    FieldComparator::MissingValue missingValue;
    const FieldType* fieldType;
    StringSortMode stringSortMode;
    inline static std::atomic<StringSortMode> stringSortModeOverride =
        StringSortMode::DEFAULT;
    
public:
    // Single constructor that always requires FieldType reference
    SortField(std::string_view field, const FieldType& fieldType, SortOrder order = DESC,
              FieldComparator::MissingValue missing = FieldComparator::MISSING_LAST,
              StringSortMode stringSortMode = configuredStringSortMode())
        : fieldName(std::string(field)),
          order(order),
          missingValue(missing),
          fieldType(&fieldType),
          stringSortMode(stringSortMode) {
        assert(stringSortMode != StringSortMode::DEFAULT);
        auto& type = const_cast<FieldType&>(fieldType);
        type.requireCapability(FieldType::SORT, "sort", fieldName);
        if (!type.hasColumn()) {
            throw std::runtime_error("Sort field '" + fieldName + "' has no value column");
        }
    }
    
public:
    
    const std::string& getFieldName() const { return fieldName; }
    const FieldType& getFieldType() const { return *fieldType; }
    SortOrder getOrder() const { return order; }
    bool isReversed() const { 
        // For ascending order, we want smaller values first (not reversed)
        // For descending order, we want larger values first (reversed)
        return order == DESC; 
    }
    FieldComparator::MissingValue getMissingValue() const { return missingValue; }
    StringSortMode getStringSortMode() const { return stringSortMode; }

    static StringSortMode configuredStringSortMode() {
        StringSortMode override = stringSortModeOverride.load();
        if (override != StringSortMode::DEFAULT) return override;

        // Environment overrides are process settings. Resolve once instead
        // of scanning the environment for every sort specification.
        static const StringSortMode environmentMode = [] {
            const char* configured = std::getenv("LUXIR_STRING_SORT");
            if (configured == nullptr || *configured == '\0' ||
                std::string_view(configured) == "segment") {
                return StringSortMode::SEGMENT;
            }
            if (std::string_view(configured) == "global") {
                return StringSortMode::GLOBAL;
            }
            LOG_WARN("Ignoring invalid LUXIR_STRING_SORT='{}'; expected global or segment",
                     configured);
            return StringSortMode::SEGMENT;
        }();
        return environmentMode;
    }

    static StringSortMode setStringSortModeForTests(StringSortMode value) {
        return stringSortModeOverride.exchange(value);
    }
    
    std::unique_ptr<FieldComparator> createComparator(
        IndexReader& reader) const {
        auto fields = reader.field(fieldName);
        // Handle regular field types based on FieldType
        FieldType::Type type = const_cast<FieldType*>(fieldType)->type();
        if (FieldType::isNumericColumn(type)) {
            // INT, BOOLEAN and DATE sort on the raw column values.
            // FLOAT/DOUBLE columns store sortable bits whose int64 order
            // matches the floating point order, so the int comparator
            // works on the encoded values as-is.
            return std::make_unique<SimpleNumericFieldComparator>(
                isReversed(), missingValue, fields
            );
        }
        switch (FieldType::storage(type)) {
            case FieldType::Storage::TERMS: {
                // Use FieldType information to determine if this is an indexed string field
                if (const_cast<FieldType*>(fieldType)->isSet(FieldType::INDEX_DOCS)) {
                    if (stringSortMode == StringSortMode::SEGMENT &&
                        reader.segments().size() > 1) {
                        return std::make_unique<SegmentOrdComparator>(
                            isReversed(), missingValue, fields
                        );
                    }
                    // Use GlobalOrdComparator for indexed string fields
                    // Build OrdMap only if needed (multi-segment case)
                    std::shared_ptr<OrdMap> ordMap;
                    if (reader.segments().size() > 1) {
                        ordMap = reader.getOrdMap(fieldName);
                    }
                    return std::make_unique<GlobalOrdComparator>(
                        ordMap, isReversed(), missingValue, fields
                    );
                } else {
                    // Use StrColComparator for non-indexed string columns
                    return std::make_unique<StrColComparator>(
                        isReversed(), missingValue, fields
                    );
                }
            }

            default:
                throw std::logic_error("Unhandled sort storage");
        }
    }
};

class SortClause {
public:
    enum Kind {
        COLUMN,
        SCORE,
        DOC,
        EXPR
    };

private:
    Kind kind;
    SortField::SortOrder order;
    std::optional<SortField> sortField;
    const ValueProgram* valueProgram = nullptr;

public:
    explicit SortClause(SortField field)
        : kind(COLUMN), order(field.getOrder()), sortField(std::move(field)) {}

    SortClause(Kind kind, SortField::SortOrder order)
        : kind(kind), order(order) {
        assert(kind == SCORE || kind == DOC);
    }

    SortClause(const ValueProgram& valueProgram, SortField::SortOrder order)
        : kind(EXPR), order(order), valueProgram(&valueProgram) {}

    Kind getKind() const { return kind; }
    SortField::SortOrder getOrder() const { return order; }
    const SortField& getSortField() const {
        assert(kind == COLUMN);
        return *sortField;
    }
    const ValueProgram& getValueProgram() const {
        assert(kind == EXPR);
        return *valueProgram;
    }
};

struct SortPlan {
    std::vector<SortClause> clauses;
    bool useFieldSort = false;
    bool rankNeedsScores = true;

    // Whether the matches of a request in a segment whose docs are in
    // `order` (its index sort) arrive in this plan's order, ties by docid
    // included, so the first hits in docid order are the best. Leading keys
    // of the order that `pinned` says every match holds at one value do not
    // order the matches and are skipped (one tenant's docs under a
    // tenant-then-time order are in time order). After them every clause must
    // be a plain column sort on the order's key at the same place, in the
    // same direction and with docs without a value at the same end. Every key
    // involved must be single-valued in the segment; the keys the clauses
    // sort by must be numeric columns, a skipped key may also be a string.
    template <typename Pinned>
    bool followsIndexSort(const IndexSortSpec& order, PostingsReader& segment, Pinned&& pinned) const {
        if (!useFieldSort || clauses.empty()) return false;
        auto singleValued = [&](const std::string& field, bool numeric) {
            const auto* info = segment.fieldInfo(field);
            if (info == nullptr) return true;
            if (info->endValueRanks()) return false;
            return FieldType::isNumericColumn(info->type) || (!numeric && info->type == FieldType::STRING);
        };
        auto column = [&](size_t i) -> const SortField* {
            return clauses[i].getKind() == SortClause::COLUMN ? &clauses[i].getSortField() : nullptr;
        };
        const SortField* first = column(0);
        if (first == nullptr) return false;
        size_t start = 0;
        while (start < order.keys.size() && order.keys[start].field != first->getFieldName()) {
            const IndexSortKey& key = order.keys[start];
            if (key.order == IndexSortKey::Order::HILBERT || !singleValued(key.field, false) || !pinned(key.field)) {
                return false;
            }
            start++;
        }
        if (clauses.size() > order.keys.size() - start) return false;
        for (size_t i = 0; i < clauses.size(); i++) {
            const SortField* field = column(i);
            if (field == nullptr) return false;
            const IndexSortKey& key = order.keys[start + i];
            if (key.order == IndexSortKey::Order::HILBERT || key.field != field->getFieldName()) return false;
            if ((key.order == IndexSortKey::Order::DESC) != field->isReversed()) return false;
            if (key.missingFirst != (field->getMissingValue() == FieldComparator::MISSING_FIRST)) return false;
            if (!FieldType::isNumericColumn(const_cast<FieldType&>(field->getFieldType()).type())) return false;
            if (!singleValued(key.field, true)) return false;
        }
        return true;
    }
};

} // namespace luxir
