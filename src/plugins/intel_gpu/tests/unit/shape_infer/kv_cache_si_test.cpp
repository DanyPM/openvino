// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "test_utils.h"

#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/kv_cache.hpp>
#include <intel_gpu/primitives/data.hpp>

#include "kv_cache_inst.h"

#include "program_wrapper.h"

#include <cmath>
#include <algorithm>

using namespace cldnn;
using namespace ::tests;

namespace shape_infer_tests {

struct kv_cache_test_params {
    std::vector<layout> input_layouts;
    int64_t concat_axis;
    int64_t gather_axis;
    bool indirect;
    layout expected_layout;
};

class kv_cache_test : public testing::TestWithParam<kv_cache_test_params> { };

TEST_P(kv_cache_test, shape_infer) {
    auto p = GetParam();

    auto& engine = get_test_engine();

    cldnn::program prog(engine);
    std::vector<std::shared_ptr<input_layout>> input_prims;
    std::vector<input_info> input_prims_ids;
    for (size_t i = 0; i < p.input_layouts.size(); i++) {
        auto prim_id = "data" + std::to_string(i);
        auto data_layout_prim = std::make_shared<input_layout>(prim_id, p.input_layouts[i]);
        input_prims.push_back(data_layout_prim);
        input_prims_ids.push_back(input_info(prim_id));
    }

    ov::op::util::VariableInfo info{p.input_layouts[0].get_partial_shape(), p.input_layouts[0].data_type, "v0"};

    auto kv_cache_prim = std::make_shared<kv_cache>("output", input_prims_ids, info, p.concat_axis, p.gather_axis, p.indirect, false, false);
    auto& kv_cache_node = prog.get_or_create(kv_cache_prim);
    for (size_t i = 0; i < p.input_layouts.size(); i++) {
        auto& input_node = prog.get_or_create(input_prims[i]);
        program_wrapper::add_connection(prog, input_node, kv_cache_node);
    }

    auto params = kv_cache_node.get_kernel_impl_params();
    auto res = kv_cache_inst::calc_output_layouts<ov::PartialShape>(kv_cache_node, *params);

    ASSERT_EQ(res.size(), 1);
    ASSERT_EQ(res[0], p.expected_layout);
}

INSTANTIATE_TEST_SUITE_P(smoke, kv_cache_test,
    testing::ValuesIn(std::vector<kv_cache_test_params>{
        {
            {
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
                layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx},
            },
            2,
            0,
            false,
            layout{ov::PartialShape{-1, 2, -1, 4}, data_types::f32, format::bfyx}
        },
        {
            {
                layout{ov::PartialShape{1, 2, 0, 4}, data_types::f16, format::bfyx},
                layout{ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx},
            },
            2,
            0,
            false,
            layout{ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx}
        },
    }));

struct kv_cache_trim_test_params {
    int64_t slice_end;
    int64_t kept_length;
};

class kv_cache_trim_test : public testing::TestWithParam<kv_cache_trim_test_params> {};

// The kept part of the past is past[:, :, 0:slice_end]
TEST_P(kv_cache_trim_test, keeps_the_same_length_as_slice) {
    const auto& p = GetParam();
    auto& engine = get_test_engine();
    const int64_t past_length = 10;
    const int64_t new_length = 3;
    const std::vector<layout> layouts{layout{ov::PartialShape{1, 2, past_length, 4}, data_types::f16, format::bfyx},
                                      layout{ov::PartialShape{1, 2, new_length, 4}, data_types::f16, format::bfyx},
                                      layout{ov::PartialShape{1}, data_types::i64, format::bfyx}};

    cldnn::program prog(engine);
    std::vector<std::shared_ptr<input_layout>> input_prims;
    std::vector<input_info> input_ids;
    for (size_t i = 0; i < layouts.size(); i++) {
        const auto id = "data" + std::to_string(i);
        input_prims.push_back(std::make_shared<input_layout>(id, layouts[i]));
        input_ids.push_back(input_info(id));
    }
    const ov::op::util::VariableInfo info{ov::PartialShape{1, 2, -1, 4}, data_types::f16, "v0"};
    const bool trim = true;
    auto kv_cache_prim = std::make_shared<kv_cache>("output", input_ids, info, 2, 0, false, trim, false);
    auto& kv_cache_node = prog.get_or_create(kv_cache_prim);
    for (auto& input_prim : input_prims) {
        program_wrapper::add_connection(prog, prog.get_or_create(input_prim), kv_cache_node);
    }

    auto slice_end = engine.allocate_memory(layouts[2]);
    set_values<int64_t>(slice_end, {p.slice_end});
    auto params = kv_cache_node.get_kernel_impl_params();
    params->memory_deps[2] = slice_end;

    EXPECT_EQ(kv_cache_inst::compute_trim_length(*params, *kv_cache_prim), past_length - p.kept_length);
    const auto res = kv_cache_inst::calc_output_layouts<ov::PartialShape>(kv_cache_node, *params);
    ASSERT_EQ(res.size(), 1);
    EXPECT_EQ(res[0].get_partial_shape(), ov::PartialShape({1, 2, p.kept_length + new_length, 4}));
}

TEST(kv_cache_max_pad_test, empty_sequence_can_use_the_whole_buffer) {
    const size_t buffer_size = 1 * 2 * 16 * 4;
    EXPECT_EQ(kv_cache_inst::get_max_pad({ov::PartialShape{1, 2, 10, 4}, data_types::f16, format::bfyx}, buffer_size, 2), 6);
    EXPECT_EQ(kv_cache_inst::get_max_pad({ov::PartialShape{1, 2, 0, 4}, data_types::f16, format::bfyx}, buffer_size, 2), 16);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         kv_cache_trim_test,
                         testing::Values(kv_cache_trim_test_params{7, 7},
                                         kv_cache_trim_test_params{10, 10},
                                         kv_cache_trim_test_params{0, 0},
                                         kv_cache_trim_test_params{-1, 9},
                                         kv_cache_trim_test_params{-12, 0},
                                         kv_cache_trim_test_params{INT32_MAX, 10}));

}  // shape_infer_tests
