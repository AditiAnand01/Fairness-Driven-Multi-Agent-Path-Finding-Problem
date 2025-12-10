from typing import List, Tuple, Dict, Iterator
import time
from agent import Agent
from dag import DAGNode, build_agent_dag, reconstruct_path
from a_star import a_star


# Utilities
def welfare_vector(costs: Tuple[float, ...], agents: List["Agent"]) -> List[float]:
    return [agents[i].u - costs[i] for i in range(len(agents))]


# Fairness Check Modules
def check_envy_free(costs: Tuple[float, ...], agents: List[Agent], epsilon: float) -> bool:
    """Check envy-freeness: max welfare difference within epsilon tolerance."""
    W = welfare_vector(costs, agents)
    return max(W) - min(W) <= epsilon + 1e-6


def check_max_min_fairness(graph, agents, steps, delta: int, cache=None) -> bool:
    """
    Check max-min fairness:
    No agent can strictly improve its welfare without hurting
    someone with equal or lower welfare.
    
    Args:
        graph: environment graph
        agents: list of Agent objects
        steps: tuple of each agent's steps (path lengths)
        delta: optional max number of steps to check back (default = full exact)
        cache: optional dict for caching existence checks
        
    Returns:
        True if allocation is max-min fair.
    """
    if cache is None:
        cache = {}

    n = len(agents)
    # Convert steps to costs
    costs = tuple(steps[i] * agents[i].c_step for i in range(n))
    Wi = welfare_vector(costs, agents)

    # Order agents from worst to best
    order = sorted(range(n), key=lambda idx: Wi[idx])

    for idx, i in enumerate(order):
        prefix = order[:idx]  # agents with lower or equal welfare

        # Max reduction allowed
        max_reduce = steps[i] if delta is None else min(delta, steps[i])

        # Try improving agent i’s welfare by reducing steps progressively
        for k in range(1, max_reduce + 1):
            alt = list(steps)
            alt[i] = max(0, steps[i] - k)

            # Ensure worse-off agents not harmed (their steps shouldn’t increase)
            if any(alt[j] > steps[j] for j in prefix):
                continue

            alt = tuple(alt)

            # Cached existence check
            if alt in cache:
                feasible = cache[alt]
            else:
                feasible = exists_nonconflicting_solution(graph, agents, alt)
                cache[alt] = feasible

            # If agent i can improve and it’s feasible → not max–min fair
            if feasible:
                return False

    return True




def check_proportional_fairness(S, Pi, si, agents, eps=1e-9) -> bool:
    """Check proportional fairness by pairwise welfare ratios."""
    ci = tuple(si[j] * agents[j].c_step for j in range(len(agents)))
    Wi = welfare_vector(ci, agents)

    for (Pj, sj) in S:
        cj = tuple(sj[j] * agents[j].c_step for j in range(len(agents)))
        if (Pj, cj) == (Pi, ci):
            continue
        Wj = welfare_vector(cj, agents)

        score = 0.0
        for k in range(len(agents)):
            denom = Wi[k] if abs(Wi[k]) > eps else eps
            score += (Wj[k] - Wi[k]) / denom
        if score > 0:
            return False
    return True


# Conflict Checking 
def conflict_free_paths(paths: Tuple[List[Tuple[int,int]], ...]) -> bool:
    max_len = max(len(p) for p in paths)
    for t in range(max_len):
        seen = set()
        for p in paths:
            if t < len(p):
                pos = p[t]
                if pos in seen:
                    return False
                seen.add(pos)
        # edge-swap
        for i in range(len(paths)):
            if t+1 < len(paths[i]):
                for j in range(i+1, len(paths)):
                    if t+1 < len(paths[j]):
                        if paths[i][t] == paths[j][t+1] and paths[j][t] == paths[i][t+1]:
                            return False
    return True



# DAG Caching 
_dag_cache: Dict[Tuple[int, Tuple[int,int], Tuple[int,int], int], List[DAGNode]] = {}
_leaf_paths_cache: Dict[Tuple[int, Tuple[int,int], Tuple[int,int], int], List[List[Tuple[int,int]]]] = {}

def build_agent_dag_cached(graph, agent, path_steps):
    key = (id(graph), tuple(agent.start), tuple(agent.goal), int(path_steps))
    dag = _dag_cache.get(key)
    if dag is None:
        dag = build_agent_dag(graph, agent, path_steps)
        _dag_cache[key] = dag
    return dag

def build_agent_leafpaths_cached(graph, agent, path_steps):
    key = (id(graph), tuple(agent.start), tuple(agent.goal), int(path_steps))
    lp = _leaf_paths_cache.get(key)
    if lp is None:
        dag_nodes = build_agent_dag_cached(graph, agent, path_steps)
        lp = [reconstruct_path(n) for n in dag_nodes if len(n.children) == 0 and n.pos == agent.goal]
        _leaf_paths_cache[key] = lp
    return lp


# Joint Plans from DAGs 
def iter_joint_plans_from_dags(
    leaves_per_agent: List[List[List[Tuple[int,int]]]],
    agents: List[Agent]
) -> Iterator[Tuple[List[Tuple[int, int]], ...]]:
    """
    DFS through leaf-paths yielding conflict-free joint plans.
    Incremental bookkeeping (occupied_time, occupied_edges) avoids rebuilding sets.
    """

    n = len(agents)
    # agent visitation order: fewest leaf options first
    agent_order = sorted(range(n), key=lambda i: len(leaves_per_agent[i]))
    ordered_leaves = [leaves_per_agent[i] for i in agent_order]

    occupied_time: Dict[int, set] = {}
    occupied_edges: set = set()
    chosen_paths: List[List[Tuple[int,int]]] = []
    solutions_yielded = 0

    def can_place_path(path: List[Tuple[int,int]]) -> bool:
        for t, pos in enumerate(path):
            s = occupied_time.get(t)
            if s is not None and pos in s:
                return False
        for t in range(len(path) - 1):
            if (path[t+1], path[t], t) in occupied_edges:
                return False
        return True

    def place_path(path: List[Tuple[int,int]]):
        for t, pos in enumerate(path):
            occupied_time.setdefault(t, set()).add(pos)
        for t in range(len(path) - 1):
            occupied_edges.add((path[t], path[t+1], t))

    def remove_path(path: List[Tuple[int,int]]):
        for t, pos in enumerate(path):
            s = occupied_time.get(t)
            if s:
                s.discard(pos)
                if not s:
                    occupied_time.pop(t, None)
        for t in range(len(path) - 1):
            occupied_edges.discard((path[t], path[t+1], t))

    def dfs(idx: int):
        nonlocal solutions_yielded
        if max_solutions is not None and solutions_yielded >= max_solutions:
            return

        if idx == n:
            ordered_by_agent = [None] * n
            for pos, agent_idx in enumerate(agent_order):
                ordered_by_agent[agent_idx] = chosen_paths[pos][:]
            solutions_yielded += 1
            yield tuple(ordered_by_agent)
            return

        for path in ordered_leaves[idx]:
            if not can_place_path(path):
                continue
            place_path(path)
            chosen_paths.append(path)
            yield from dfs(idx + 1)
            chosen_paths.pop()
            remove_path(path)
            if max_solutions is not None and solutions_yielded >= max_solutions:
                return

    yield from dfs(0)


# Helpers 
def exists_nonconflicting_solution(graph, agents, alt_steps):
    leaves = [build_agent_leafpaths_cached(graph, agents[i], alt_steps[i]) for i in range(len(agents))]
    return next(iter_joint_plans_from_dags(leaves, agents), None) is not None

def candidate_alt_steps(steps: Tuple[int, ...], i: int, prefix: List[int], agents, delta: int):
    """Generate candidate alternative step vectors for agent i reducing its steps by ≤ delta."""
    alts = []
    for k in range(1, int(delta) + 1):
        cand = list(steps)
        cand[i] = max(0, steps[i] - k)  # shorter path for agent i
        # Ensure prefix (lower-welfare) agents are not worse off
        if all(cand[j] <= steps[j] for j in prefix):
            alts.append(tuple(cand))
    return alts

max_solutions = None # Set to an integer to limit joint plans generated

# Main Search (Fair-ICTS)
def search(graph: Dict[Tuple[int,int], List[Tuple[int,int]]],
           agents: List[Agent],
           epsilon: float,
           delta: int,
           grid: List[List[str]],
           use_envy: bool,
           use_maxmin: bool,
           use_proportional: bool,
           deadline=None) -> List[Tuple[List[Tuple[int,int]], ...]]:

    print("Starting search...")
    _dag_cache.clear()
    _leaf_paths_cache.clear()

    # Root steps = shortest path lengths
    root_steps = []
    for ag in agents:
        p0 = a_star(grid, ag.start, ag.goal, c_step=1)
        if not p0:
            return []
        root_steps.append(len(p0) - 1)
    root_steps = tuple(root_steps)

    solutions = []

    def dfs(steps, depth, max_depth):
        if deadline and time.time() > deadline:
            raise TimeoutError

        costs = tuple(steps[i] * agents[i].c_step for i in range(len(agents)))

        if use_envy and not check_envy_free(costs, agents, epsilon):
            if depth < max_depth:
                for i in range(len(agents)):
                    new_steps = list(steps)
                    new_steps[i] += 1
                    dfs(tuple(new_steps), depth+1, max_depth)
            return

        leaves = [build_agent_leafpaths_cached(graph, agents[i], steps[i]) for i in range(len(agents))]
        if any(len(L) == 0 for L in leaves):
            return

        if deadline and time.time() > deadline:
            raise TimeoutError

        first_plan = next(iter_joint_plans_from_dags(leaves, agents), None)
        if first_plan is None:
            return

        if use_maxmin and not check_max_min_fairness(graph, agents, steps, delta):
            return

        solutions.append((first_plan, steps))

        if depth < max_depth:
            for i in range(len(agents)):
                new_steps = list(steps)
                new_steps[i] += 1
                dfs(tuple(new_steps), depth+1, max_depth)

    try:
        for depth_limit in range(delta+1):
            dfs(root_steps, 0, depth_limit)
            if solutions:
                break
    except TimeoutError:
        print("Timeout inside search.")
        return []

    print(f"Found {len(solutions)} candidate solutions.")

    result = []
    for (Pi, si) in solutions:
        if use_proportional and not check_proportional_fairness(solutions, Pi, si, agents):
            continue
        result.append(Pi)

    print(f"Found {len(result)} proportional fair solutions.")
    return result

