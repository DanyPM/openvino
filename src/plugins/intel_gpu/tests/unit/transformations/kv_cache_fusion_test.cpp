// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <string>
#include <memory>

#include <openvino/core/model.hpp>
#include <openvino/pass/manager.hpp>
#include "common_test_utils/ov_test_utils.hpp"
#include <transformations/utils/utils.hpp>

#include <plugin/transformations/kv_cache_fusion.hpp>

#include "intel_gpu/op/read_value.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sink.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/strided_slice.hpp"
#include "openvino/op/variadic_split.hpp"
#include "intel_gpu/op/kv_cache.hpp"

using namespace testing;
using namespace ov::intel_gpu;

TEST_F(TransformationTestsF, KVCacheFusionTest1) {
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
        auto past = std::make_shared<ov::op::v6::ReadValue>(variable);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, parameter}, 2);
        auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto result = std::make_shared<ov::op::v0::Result>(concat);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, ov::ParameterVector{parameter});
        manager.register_pass<KVCacheFusion>();
    }
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
        auto past = std::make_shared<ov::intel_gpu::op::ReadValue>(variable);
        auto kv_cache = std::make_shared<ov::intel_gpu::op::KVCache>(past, parameter, variable, 2, ov::element::f16);
        auto result = std::make_shared<ov::op::v0::Result>(kv_cache);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter});
    }
}

TEST_F(TransformationTestsF, KVCacheFusionTest2) {
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f32, "v0"});
        auto past = std::make_shared<ov::op::v6::ReadValue>(variable);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, -1, 80});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto gather_past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, axis);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather_past, parameter}, 2);
        auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto result = std::make_shared<ov::op::v0::Result>(concat);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, ov::ParameterVector{parameter, beam_idx});
        manager.register_pass<KVCacheFusion>();
    }
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f32, "v0"});
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, -1, 80});
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto past = std::make_shared<ov::intel_gpu::op::ReadValue>(variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto gather_past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, axis);
        auto kv_cache = std::make_shared<ov::intel_gpu::op::KVCache>(gather_past, parameter, variable, 2, ov::element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(kv_cache);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter, beam_idx});
    }
}

// Capturing a case when 1st input to Concat is a Node with multiple outputs
TEST_F(TransformationTestsF, KVCacheFusionTest3) {
        {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f32, "v0"});
        auto past = std::make_shared<ov::op::v6::ReadValue>(variable);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, -1, 80});
        auto var_split = std::make_shared<ov::op::v1::VariadicSplit>(parameter,
                                                                     ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1}),
                                                                     ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {32}));
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto gather_past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, axis);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather_past, var_split->output(0)}, 2);
        auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto result = std::make_shared<ov::op::v0::Result>(concat);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, ov::ParameterVector{parameter, beam_idx});
        manager.register_pass<KVCacheFusion>();
    }
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f32, "v0"});
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 32, -1, 80});
        auto var_split = std::make_shared<ov::op::v1::VariadicSplit>(parameter,
                                                                     ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {1}),
                                                                     ov::op::v0::Constant::create(ov::element::i32, ov::Shape{1}, {32}));
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        auto past = std::make_shared<ov::intel_gpu::op::ReadValue>(variable);
        auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{}, 0);
        auto gather_past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, axis);
        auto kv_cache = std::make_shared<ov::intel_gpu::op::KVCache>(gather_past, var_split->output(0), variable, 2, ov::element::f32);
        auto result = std::make_shared<ov::op::v0::Result>(kv_cache);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter, beam_idx});
    }
}

TEST_F(TransformationTestsF, KVCacheFusionTest4) {
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
        auto past = std::make_shared<ov::op::v6::ReadValue>(variable);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
        auto past_seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});
        auto start = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto step = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto slice_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
        auto slice = std::make_shared<ov::op::v8::Slice>(past, start, past_seq_len, step, slice_axis);
        auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{slice, parameter}, 2);
        auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
        auto result = std::make_shared<ov::op::v0::Result>(concat);

        model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, ov::ParameterVector{parameter, past_seq_len});
        manager.register_pass<KVCacheFusion>();
    }
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
        auto past_seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{1});
        auto past = std::make_shared<ov::intel_gpu::op::ReadValue>(variable);
        auto kv_cache = std::make_shared<ov::intel_gpu::op::KVCache>(past, parameter, past_seq_len, variable, 2, ov::element::f16);
        auto result = std::make_shared<ov::op::v0::Result>(kv_cache);

        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter, past_seq_len});
    }
}

TEST_F(TransformationTestsF, KVCacheFusionKeepsIntegerStateUnfused) {
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, -1, 1, 1}, ov::element::i32, "pos"});
    auto past = std::make_shared<ov::op::v6::ReadValue>(variable);
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1, -1, 1, 1});
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past, parameter}, 1);
    auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
    auto result = std::make_shared<ov::op::v0::Result>(concat);

    model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, ov::ParameterVector{parameter});
    manager.register_pass<KVCacheFusion>();
}

namespace {
// Slice becomes StridedSlice in the common transformations, before KVCacheFusion.
std::shared_ptr<ov::Model> make_strided_slice_model(int64_t slice_start, int64_t concat_axis, bool with_beam_idx) {
    auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
    std::shared_ptr<ov::Node> past = std::make_shared<ov::op::v6::ReadValue>(variable);
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
    auto end = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{3});
    ov::ParameterVector parameters{parameter, end};
    if (with_beam_idx) {
        auto beam_idx = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{1});
        past = std::make_shared<ov::op::v8::Gather>(past, beam_idx, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        parameters.push_back(beam_idx);
    }
    auto start = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {slice_start, slice_start, slice_start});
    auto stride = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {1, 1, 1});
    const std::vector<int64_t> mask{1, 1, 0};
    auto slice = std::make_shared<ov::op::v1::StridedSlice>(past, start, end, stride, mask, mask);
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{slice, parameter}, concat_axis);
    auto present = std::make_shared<ov::op::v6::Assign>(concat, variable);
    auto result = std::make_shared<ov::op::v0::Result>(concat);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::SinkVector{present}, parameters);
}
}  // namespace

class KVCacheFusionStridedSliceTest : public TransformationTestsF, public ::testing::WithParamInterface<int64_t> {};

TEST_P(KVCacheFusionStridedSliceTest, FusesSliceFromZero) {
    const auto concat_axis = GetParam();
    model = make_strided_slice_model(0, concat_axis, false);
    manager.register_pass<KVCacheFusion>();
    {
        auto variable = std::make_shared<ov::op::util::Variable>(ov::op::util::VariableInfo{{1, 32, -1, 80}, ov::element::f16, "v0"});
        auto past = std::make_shared<ov::intel_gpu::op::ReadValue>(variable);
        auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, -1, 80});
        auto end = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{3});
        auto kept_length = std::make_shared<ov::op::v8::Gather>(end,
                                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
                                                                ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
        auto kv_cache = std::make_shared<ov::intel_gpu::op::KVCache>(past, parameter, kept_length, variable, concat_axis, ov::element::f16);
        auto result = std::make_shared<ov::op::v0::Result>(kv_cache);
        model_ref = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{parameter, end});
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke, KVCacheFusionStridedSliceTest, ::testing::Values(2, -2));

TEST_F(TransformationTestsF, KVCacheFusionKeepsStridedSliceFromOne) {
    model = make_strided_slice_model(1, 2, false);
    manager.register_pass<KVCacheFusion>();
}

TEST_F(TransformationTestsF, KVCacheFusionKeepsStridedSliceOfReorderedCache) {
    model = make_strided_slice_model(0, 2, true);
    manager.register_pass<KVCacheFusion>();
}
