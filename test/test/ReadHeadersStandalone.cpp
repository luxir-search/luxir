// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
// This translation unit deliberately includes no project infrastructure or test framework.
#include "luxir/store/CacheCore.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadRound.h"
#include <type_traits>

static_assert(!std::is_copy_constructible_v<luxir::ReadScope>);
static_assert(!std::is_move_constructible_v<luxir::ReadScope>);
static_assert(!std::is_copy_constructible_v<luxir::ReadRound>);
static_assert(!std::is_move_constructible_v<luxir::ReadRound>);
static_assert(std::is_trivially_copyable_v<luxir::ReadRange>);
static_assert(std::is_abstract_v<luxir::cache::CacheCore>);
