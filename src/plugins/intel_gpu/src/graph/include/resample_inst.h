// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once
#include "intel_gpu/primitives/resample.hpp"
#include "primitive_inst.h"

#include <memory>
#include <string>

namespace cldnn {
/// @brief Sets resample_scales of @p params from the scales input if the descriptor does not define the scales and memory_deps has the input.
void update_resample_scales(kernel_impl_params& params);

template <>
struct typed_program_node<resample> : public typed_program_node_base<resample> {
    using parent = typed_program_node_base<resample>;
    typed_program_node(const std::shared_ptr<resample> prim, program& prog) : parent(prim, prog) {
        support_padding_all(true);
    }

public:
    using parent::parent;

    program_node& input() const { return get_dependency(0); }

    std::vector<size_t> get_shape_infer_dependencies() const override {
        // if vector of sizes or scales exists, resample in CreateInterpolateOp generates no dependency for inputs of sizes and scales
        if (!typed_desc()->sizes.empty() && !typed_desc()->scales.empty()) {
            return {};
        }
        return {1, 2};
    }

    using parent::get_kernel_impl_params;
    std::unique_ptr<kernel_impl_params> get_kernel_impl_params(const std::vector<layout>& in_layouts, const std::vector<layout>& out_layouts) const override {
        auto params = parent::get_kernel_impl_params(in_layouts, out_layouts);
        update_resample_scales(*params);
        return params;
    }
};

using resample_node = typed_program_node<resample>;

template <>
class typed_primitive_inst<resample> : public typed_primitive_inst_base<resample> {
    using parent = typed_primitive_inst_base<resample>;
    using parent::parent;

public:
    template<typename ShapeType>
    static std::vector<layout> calc_output_layouts(resample_node const& /*node*/, const kernel_impl_params& impl_param);
    static layout calc_output_layout(resample_node const& node, kernel_impl_params const& impl_param);
    static std::string to_string(resample_node const& node);
    void update_output_memory() override;

    typed_primitive_inst(network& network, const resample_node& node);

private:
    void on_execute() override;
};

using resample_inst = typed_primitive_inst<resample>;

}  // namespace cldnn
