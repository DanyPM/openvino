// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fuse_moe_router.hpp"

#include <algorithm>
#include <memory>

#include "intel_gpu/op/moe_router_fused.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/op.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/pattern.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace ov::intel_gpu {
using namespace ov::pass::pattern;
using namespace ov::pass;

namespace {

/// The fused router may order the selected experts differently from TopK, so only its own weights and indices may be used together.
/// This is not possible if the TopK values have consumers besides the ones that the fusion removes, or if a Result reads the indices
/// directly or through one Convert: the names of the model output belong to the replaced node.
bool has_irreplaceable_topk_consumer(const std::shared_ptr<ov::Node>& topk, size_t removed_values_consumers) {
    const auto feeds_result = [](const ov::Output<ov::Node>& output) {
        const auto consumers = output.get_target_inputs();
        return std::any_of(consumers.begin(), consumers.end(), [](const ov::Input<ov::Node>& consumer) {
            return ov::is_type<ov::op::v0::Result>(consumer.get_node());
        });
    };
    const auto indices_consumers = topk->output(1).get_target_inputs();
    return topk->output(0).get_target_inputs().size() != removed_values_consumers || feeds_result(topk->output(1)) ||
           std::any_of(indices_consumers.begin(), indices_consumers.end(), [&](const ov::Input<ov::Node>& consumer) {
               return ov::is_type<ov::op::v0::Convert>(consumer.get_node()) && feeds_result(consumer.get_node()->output(0));
           });
}

/// Redirects every consumer of the TopK indices to the indices of the fused router. A Convert to the type of the router is bypassed.
void replace_topk_indices(const std::shared_ptr<ov::Node>& topk, const std::shared_ptr<ov::Node>& router_node) {
    const auto topk_indices = topk->output(1);
    const auto router_indices = router_node->output(1);
    auto direct_indices = router_indices;
    for (auto consumer : topk_indices.get_target_inputs()) {
        const auto* convert = ov::as_type<ov::op::v0::Convert>(consumer.get_node());
        if (convert && convert->get_element_type() == router_indices.get_element_type()) {
            for (auto convert_consumer : convert->output(0).get_target_inputs()) {
                convert_consumer.replace_source_output(router_indices);
            }
        } else if (convert) {
            consumer.replace_source_output(router_indices);
        } else {
            if (direct_indices.get_element_type() != topk_indices.get_element_type()) {
                direct_indices = std::make_shared<ov::op::v0::Convert>(router_indices, topk_indices.get_element_type());
                ov::copy_runtime_info(topk, direct_indices.get_node_shared_ptr());
            }
            consumer.replace_source_output(direct_indices);
        }
    }
}

}  // namespace

FuseMoESoftmaxRouter::FuseMoESoftmaxRouter(const std::vector<ov::element::Type>& supported_activation_types) {
    auto routing_matmul = wrap_type<ov::op::v0::MatMul>(type_matches_any(supported_activation_types));

    auto softmax_m = wrap_type<ov::op::v8::Softmax>({routing_matmul}, consumers_count(1));
    auto topk_k_m = wrap_const();
    auto topk_m = wrap_type_strict_index<ov::op::v11::TopK>({softmax_m, topk_k_m});

    auto reduce_m = wrap_type<ov::op::v1::ReduceSum>({topk_m->output(0), any_input()}, consumers_count(1));
    auto norm_m = wrap_type<ov::op::v1::Divide>({topk_m->output(0), reduce_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto topk = pattern_map.at(topk_m).get_node_shared_ptr();
        // ReduceSum and Divide
        if (has_irreplaceable_topk_consumer(topk, 2)) {
            return false;
        }
        const auto& topk_in_shape = pattern_map.at(softmax_m).get_partial_shape();
        const auto& topk_out_shape = m.get_pattern_map().at(topk_m)->output(0).get_partial_shape();
        for (const auto& shape : {topk_in_shape, topk_out_shape}) {
            if (shape.rank().is_dynamic() || shape.size() == 0 || shape.rbegin()->is_dynamic()) {
                return false;
            }
        }

        const OutputVector router_args{pattern_map.at(routing_matmul)};

        const size_t num_expert = topk_in_shape.rbegin()->get_length();
        const size_t top_k = topk_out_shape.rbegin()->get_length();
        const ov::intel_gpu::op::MoERouterFused::Config router_config{num_expert, top_k, ov::intel_gpu::op::MoERouterFused::RoutingType::SOFTMAX};

        auto router_node = std::make_shared<ov::intel_gpu::op::MoERouterFused>(router_args, router_config);
        ov::copy_runtime_info(m.get_match_root(), router_node);

        OPENVINO_ASSERT(ov::replace_output_update_name(pattern_map.at(norm_m), router_node->output(0)), "MoERouter fusion failed");

        replace_topk_indices(topk, router_node);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(norm_m, "FuseMoESoftmaxRouter");
    this->register_matcher(matcher, callback);
}

FuseMoESigmoidRouter::FuseMoESigmoidRouter(const std::vector<ov::element::Type>& supported_activation_types) {
    auto routing_matmul = wrap_type<ov::op::v0::MatMul>(type_matches_any(supported_activation_types));

    auto sigmoid_m = wrap_type<ov::op::v0::Sigmoid>({routing_matmul});
    auto routing_bias_m = any_input();
    auto add_m = wrap_type<ov::op::v1::Add>({sigmoid_m, routing_bias_m}, consumers_count(1));
    auto topk_m = wrap_type_strict_index<ov::op::v11::TopK>({add_m, wrap_const()});

    auto convert_topk_m = wrap_type<ov::op::v0::Convert>({topk_m->output(1)});
    auto indices_m = convert_topk_m | topk_m->output(1);
    auto gather_el_m = wrap_type<ov::op::v6::GatherElements>({sigmoid_m, indices_m});
    auto reduce_m = wrap_type<ov::op::v1::ReduceSum>({gather_el_m, any_input()}, consumers_count(1));

    // Note: only scalar eps is supported for now
    auto eps_value_m = wrap_type<ov::op::v0::Constant>([](const ov::Output<ov::Node>& output) {
        return ov::shape_size(output.get_shape()) == 1;
    });
    auto add_eps_m = wrap_type<ov::op::v1::Add>({reduce_m, eps_value_m}, consumers_count(1));
    auto norm_m = wrap_type<ov::op::v1::Divide>({gather_el_m, add_eps_m});

    ov::matcher_pass_callback callback = [=, this](ov::pass::pattern::Matcher& m) {
        if (transformation_callback(m.get_match_root())) {
            return false;
        }
        const auto& pattern_map = m.get_pattern_value_map();
        const auto topk = pattern_map.at(topk_m).get_node_shared_ptr();
        // The weights are gathered from the Sigmoid, not from the TopK values
        if (has_irreplaceable_topk_consumer(topk, 0)) {
            return false;
        }
        const auto& topk_in_shape = pattern_map.at(add_m).get_partial_shape();
        const auto& topk_out_shape = m.get_pattern_map().at(topk_m)->output(1).get_partial_shape();
        for (const auto& shape : {topk_in_shape, topk_out_shape}) {
            if (shape.rank().is_dynamic() || shape.size() == 0 || shape.rbegin()->is_dynamic()) {
                return false;
            }
        }

        const size_t top_k = topk_out_shape.rbegin()->get_length();
        const size_t num_expert = topk_in_shape.rbegin()->get_length();
        const ov::intel_gpu::op::MoERouterFused::Config router_config{num_expert, top_k, ov::intel_gpu::op::MoERouterFused::RoutingType::SIGMOID_BIAS};

        OutputVector router_args{pattern_map.at(routing_matmul)};
        router_args.push_back(pattern_map.at(routing_bias_m));
        router_args.push_back(pattern_map.at(eps_value_m));

        auto router_node = std::make_shared<ov::intel_gpu::op::MoERouterFused>(router_args, router_config);
        ov::copy_runtime_info(m.get_match_root(), router_node);

        OPENVINO_ASSERT(ov::replace_output_update_name(pattern_map.at(norm_m), router_node->output(0)), "MoERouter fusion failed");
        replace_topk_indices(topk, router_node);
        return true;
    };

    auto matcher = std::make_shared<ov::pass::pattern::Matcher>(norm_m, "FuseMoESigmoidRouter");
    this->register_matcher(matcher, callback);
}

FuseMoERouter::FuseMoERouter(const std::vector<ov::element::Type>& supported_activation_types) {
    add_matcher<FuseMoESoftmaxRouter>(supported_activation_types);
    add_matcher<FuseMoESigmoidRouter>(supported_activation_types);
}

}  // namespace ov::intel_gpu
