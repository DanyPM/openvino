// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "openvino/pass/pass.hpp"

namespace ov::intel_gpu {

/// Assign returns its input, but the GPU primitive has no output memory of its own. This pass connects the users of the output of
/// each Assign to its input:
///
///   Value -> Assign -> User        =>        Value -> Assign
///                                                 \-> User
class BypassAssignOutput : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("ov::intel_gpu::BypassAssignOutput");
    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;
};

}  // namespace ov::intel_gpu
