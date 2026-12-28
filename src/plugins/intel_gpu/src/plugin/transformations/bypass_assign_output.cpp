// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "bypass_assign_output.hpp"

#include <algorithm>

#include "openvino/core/model.hpp"
#include "openvino/op/util/assign_base.hpp"

namespace ov::intel_gpu {

bool BypassAssignOutput::run_on_model(const std::shared_ptr<ov::Model>& model) {
    bool changed = false;
    for (const auto& node : model->get_ordered_ops()) {
        const auto assign = ov::as_type_ptr<ov::op::util::AssignBase>(node);
        if (!assign || assign->output(0).get_target_inputs().empty()) {
            continue;
        }

        // An Assign that is not registered as a sink is part of the model only through the users of its output
        const auto& sinks = model->get_sinks();
        if (std::find(sinks.begin(), sinks.end(), assign) == sinks.end()) {
            model->add_sinks({assign});
        }
        assign->output(0).replace(assign->input_value(0));
        // The names went to the input with the users, and a name belongs to one output only
        assign->output(0).set_names({});
        changed = true;
    }
    return changed;
}

}  // namespace ov::intel_gpu
