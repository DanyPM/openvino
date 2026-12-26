// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "assign_inst.h"
#include "condition_inst.h"
#include "intel_gpu/graph/program.hpp"
#include "loop_inst.h"
#include "pass_manager.h"
#include "program_node.h"
#include "read_value_inst.h"
#include "runtime_concat_order.h"

using namespace cldnn;

namespace {

using reads_map = std::unordered_map<std::string, std::vector<program_node*>>;

// Whether the output of the node can be the memory of one of its inputs. Some of these nodes are skipped only at runtime.
bool can_forward_input(const program_node& node) {
    return node.can_be_optimized() || node.is_runtime_skippable() || node.is_type<condition>() || node.is_type<loop>();
}

// Calls the function on each node which can receive the memory of the variable, starting from the read_value nodes
template <typename F>
void visit_readers(const std::vector<program_node*>& variable_reads, F&& function) {
    std::vector<program_node*> to_visit = variable_reads;
    std::unordered_set<const program_node*> visited(to_visit.begin(), to_visit.end());
    while (!to_visit.empty()) {
        auto* node = to_visit.back();
        to_visit.pop_back();
        function(node);
        if (!can_forward_input(*node)) {
            continue;
        }
        for (auto* user : node->get_users()) {
            if (visited.insert(user).second) {
                to_visit.push_back(user);
            }
        }
    }
}

void read_from_copy(const std::vector<program_node*>& variable_reads) {
    for (auto* read : variable_reads) {
        read->can_be_optimized(false);
    }
}

// Moves each assign after the last node which can read the previous state from the memory of the variable, and returns the moved ones
std::vector<program_node*> move_writes(program::nodes_ordering& po, const reads_map& reads, const std::vector<program_node*>& writes) {
    std::unordered_map<const program_node*, size_t> positions;
    for (const auto* node : po) {
        positions.emplace(node, positions.size());
    }

    std::vector<program_node*> moved;
    for (auto* write : writes) {
        program_node* last = write;
        visit_readers(reads.at(write->as<assign>().get_primitive()->variable_id), [&](program_node* node) {
            // network::build_exec_order postpones these nodes until their concat
            auto* executed_with = runtime_concat_order::is_allowed_pred(node) ? node->get_users().front() : node;
            if (positions.at(executed_with) > positions.at(last)) {
                last = executed_with;
            }
        });

        if (last != write) {
            po.erase(write);
            po.insert_next(last, write);
            moved.push_back(write);
        }
    }
    return moved;
}

}  // namespace

// read_value and the nodes which forward it give their users the memory of the variable itself, and assign overwrites this memory.
// The graph has no edge between these users and an assign whose input does not depend on them.
void order_variable_writes::run(program& p) {
    auto& po = p.get_processing_order();

    reads_map reads;
    std::vector<program_node*> writes;
    for (auto* node : po) {
        if (node->is_type<read_value>()) {
            reads[node->as<read_value>().get_primitive()->variable_id].push_back(node);
        } else if (node->is_type<assign>()) {
            writes.push_back(node);
        }
    }

    std::erase_if(writes, [&](const program_node* write) {
        return !reads.contains(write->as<assign>().get_primitive()->variable_id);
    });

    // The memory of a network output is read after the inference, so an output cannot be the memory of the variable
    for (auto* write : writes) {
        const auto& variable_reads = reads.at(write->as<assign>().get_primitive()->variable_id);
        bool is_returned = false;
        visit_readers(variable_reads, [&](const program_node* node) {
            is_returned = is_returned || (node->is_output() && can_forward_input(*node));
        });
        if (is_returned) {
            read_from_copy(variable_reads);
        }
    }

    // The users of an assign have to stay after it, so it is not moved
    std::erase_if(writes, [](const program_node* write) {
        return !write->get_users().empty();
    });

    // An assign can itself read another variable, so a move can require another one
    std::vector<program_node*> moved;
    const auto settle = [&] {
        size_t passes = 0;
        do {
            moved = move_writes(po, reads, writes);
        } while (!moved.empty() && ++passes <= writes.size());
    };
    settle();
    if (moved.empty()) {
        return;
    }

    // Variables which exchange their values have no valid order: their previous state is read from a copy
    for (auto* write : moved) {
        read_from_copy(reads.at(write->as<assign>().get_primitive()->variable_id));
    }
    settle();
    OPENVINO_ASSERT(moved.empty(), "[GPU] order_variable_writes did not find a valid processing order");
}
