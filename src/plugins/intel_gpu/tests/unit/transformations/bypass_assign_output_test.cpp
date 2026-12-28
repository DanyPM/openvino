// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/bypass_assign_output.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/negative.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"

using namespace ov;
using namespace ov::intel_gpu;

namespace {

std::shared_ptr<op::util::Variable> make_variable() {
    return std::make_shared<op::util::Variable>(op::util::VariableInfo{PartialShape{1, -1, 4}, element::f32, "v0"});
}

// The new state is read by Relu, from the output of Assign or from its input
std::shared_ptr<Model> make_model(bool use_assign_output, bool register_sink) {
    const auto variable = make_variable();
    const auto input = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{1, -1, 4});
    const auto read_value = std::make_shared<op::v6::ReadValue>(input, variable);
    const auto new_state = std::make_shared<op::v0::Negative>(input);
    const auto assign = std::make_shared<op::v6::Assign>(new_state, variable);
    const Output<Node> value = use_assign_output ? assign->output(0) : new_state->output(0);
    const auto relu = std::make_shared<op::v0::Relu>(value);
    const ResultVector results{std::make_shared<op::v0::Result>(relu), std::make_shared<op::v0::Result>(read_value)};
    return std::make_shared<Model>(results, register_sink ? SinkVector{assign} : SinkVector{}, ParameterVector{input});
}

}  // namespace

TEST_F(TransformationTestsF, BypassAssignOutput) {
    model = make_model(true, true);
    model_ref = make_model(false, true);
    manager.register_pass<BypassAssignOutput>();
}

TEST_F(TransformationTestsF, BypassAssignOutput_unused_output) {
    model = make_model(false, true);
    manager.register_pass<BypassAssignOutput>();
}

TEST_F(TransformationTestsF, BypassAssignOutput_unregistered_sink) {
    model = make_model(true, false);
    model_ref = make_model(false, true);
    manager.register_pass<BypassAssignOutput>();
}
