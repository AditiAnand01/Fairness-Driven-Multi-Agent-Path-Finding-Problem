import time, heapq, copy, gc
from typing import List, Tuple, Dict, Optional
from a_star import a_star
from utils import is_envy_free, is_max_min_fair, check_proportional_fairness


class ConstraintTreeNode:
    def __init__(self, paths: Dict[int, List[Tuple[int, int]]],
                 constraints: List[Tuple[int, str, object, int]],
                 cost: float):
        self.paths = paths
        self.constraints = constraints
        self.cost = cost

    def __lt__(self, other):
        return self.cost < other.cost


def detect_edge_conflict(path1, path2) -> Optional[Tuple[str, Tuple[Tuple[int, int], Tuple[int, int]], int]]:
    max_len = max(len(path1), len(path2))
    for t in range(1, max_len):
        prev1 = path1[t-1] if t-1 < len(path1) else path1[-1]
        curr1 = path1[t] if t < len(path1) else path1[-1]
        prev2 = path2[t-1] if t-1 < len(path2) else path2[-1]
        curr2 = path2[t] if t < len(path2) else path2[-1]

        # Swap conflict
        if prev1 == curr2 and prev2 == curr1:
            return ('edge_swap', (prev1, curr1), t)

        # Same-direction edge conflict
        if prev1 == prev2 and curr1 == curr2 and curr1 != prev1:
            return ('edge_same', (prev1, curr1), t)
    return None


def fair_cbs(grid: List[List[str]],
             starts: List[Tuple[int, int]],
             goals: List[Tuple[int, int]],
             agents,
             use_envy,
             use_maxmin,
             use_proportional,
             epsilon=1e-6,
             deadline: Optional[float] = None) -> Optional[Dict[int, List[Tuple[int, int]]]]:
    """
    Fair Conflict-Based Search (Fair-CBS) algorithm.
    Expands CBS tree, stores all conflict-free and fair solutions,
    and selects the welfare-optimal fair plan.
    Terminates early if current time exceeds the deadline.
    """

    # Root node initialization
    paths = {}
    for i, (s, g) in enumerate(zip(starts, goals)):
        if deadline and time.time() > deadline:
            print("Timeout before root initialization.")
            return None
        path = a_star(grid, s, g, agents[i].c_step)
        if not path:
            return None
        paths[i] = path

    root_cost = sum((len(paths[i]) - 1) * agents[i].c_step for i in paths)
    root = ConstraintTreeNode(paths, [], root_cost)
    open_list = [root]
    heapq.heapify(open_list)
    del paths  

    all_solutions = []
    iteration = 0
    print("Starting Fair-CBS exploration...")

    # Search
    while open_list:
        print(f"Open list size: {len(open_list)}")
        if deadline and time.time() > deadline:
            print("Deadline reached — terminating search.")
            return None

        node = heapq.heappop(open_list)
        conflict_found = False

        # Conflict detection
        for i in range(len(starts)):
            for j in range(i + 1, len(starts)):
                if deadline and time.time() > deadline:
                    conflict_found = True
                    break

                conflict = detect_edge_conflict(node.paths[i], node.paths[j])
                if conflict:
                    conflict_found = True
                    constraint_type, value, t = conflict

                    # Generate children for both agents
                    for agent in (i, j):
                        if deadline and time.time() > deadline:
                            conflict_found = True
                            break

                        # copy constraints minimally
                        new_constraints = node.constraints + [(agent, constraint_type, value, t)]
                        edge_constraints = {
                            (tt, e) for a, typ, e, tt in new_constraints
                            if a == agent and typ.startswith("edge")
                        }

                        new_paths = node.paths.copy()
                        new_path = a_star(
                            grid,
                            starts[agent],
                            goals[agent],
                            agents[agent].c_step,
                            vertex_constraints=set(),
                            edge_constraints=edge_constraints
                        )

                        if new_path:
                            new_paths[agent] = new_path
                            new_cost = sum((len(new_paths[k]) - 1) * agents[k].c_step for k in new_paths)
                            heapq.heappush(open_list, ConstraintTreeNode(new_paths, new_constraints, new_cost))

                        # cleanup
                        del new_constraints, new_paths, new_path, edge_constraints
                    break
            if conflict_found:
                break

        # Leaf node processing
        if not conflict_found and (not deadline or time.time() <= deadline):
            step_vector = tuple(len(node.paths[i]) - 1 for i in range(len(agents)))

            if use_envy and not is_envy_free(node.paths, agents, epsilon):
                del node
                continue

            all_solutions.append((node.paths.copy(), step_vector))

        # periodic cleanup to avoid buildup
        iteration += 1
        if iteration % 100 == 0:
            gc.collect()

        del node

    # Post-processing 

    if deadline and time.time() > deadline:
        print("Deadline reached — terminating search.")
        return None

    if not all_solutions:
        print("No feasible fair solution found.")
        gc.collect()
        return None

    # Fairness filtering
    fair_solutions = all_solutions
    if use_maxmin:
        fair_solutions = [
            s for s in fair_solutions
            if is_max_min_fair(s[0], all_solutions, agents)
        ]
    if use_proportional:
        fair_solutions = [
            s for s in fair_solutions
            if check_proportional_fairness(all_solutions, s[0], s[1], agents)
        ]

    if not fair_solutions:
        print("No solutions satisfy all fairness criteria.")
        del all_solutions
        gc.collect()
        return None

    # Best solution selection
    best_solution = min(
        fair_solutions,
        key=lambda s: sum((len(s[0][i]) - 1) * agents[i].c_step for i in range(len(agents)))
    )[0]

    print(f"Total fair, feasible solutions: {len(all_solutions)}")
    print(f"Remaining after fairness filters: {len(fair_solutions)}")

    # cleanup large intermediate data
    del all_solutions, fair_solutions
    gc.collect()

    return best_solution
