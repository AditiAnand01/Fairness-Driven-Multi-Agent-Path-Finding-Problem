from collections import defaultdict
from typing import List, Tuple, Dict

def read_map(file_path: str) -> List[List[str]]:
    with open(file_path, 'r') as f:
        lines = f.readlines()
    start_idx = lines.index("map\n") + 1
    grid = [list(line.strip()) for line in lines[start_idx:]]
    return grid

def create_graph_from_map(grid: List[List[str]]) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
    rows, cols = len(grid), len(grid[0])
    graph = defaultdict(list)

    for x in range(rows):
        for y in range(cols):
            if grid[x][y] != '.':
                continue  # skip obstacles
            current = (x, y)
            for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:  # 4-neighbors
                nx, ny = x + dx, y + dy
                if 0 <= nx < rows and 0 <= ny < cols and grid[nx][ny] == '.':
                    neighbor = (nx, ny)
                    graph[current].append(neighbor)

    return graph

def welfare_vector(step_costs: Tuple[int, ...], agents) -> List[float]:
    """
    Compute welfare (utility - cost) for each agent.

    Wi = ui - ci_step * steps_i
    where steps_i = number of steps in the current plan for agent i.
    """
    w = []
    for i, agent in enumerate(agents):
        Wi = agent.u - agent.c_step * step_costs[i]
        w.append(Wi)
    return w


# Fairness check functions
# 1. Envy-Freeness 

def is_envy_free(paths: Dict[int, List[Tuple[int, int]]], agents, epsilon=1e-6) -> bool:
    """
    Check envy-freeness:
    For all agents i, j:
        Wi(π_i) >= Wi(π_j) - ε
    where Wi(π_j) is welfare of agent i if they were assigned j's path.
    """
    n = len(agents)
    steps = tuple(len(paths[i]) - 1 for i in range(n))
    Wi = welfare_vector(steps, agents)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            w_i_if_j = agents[i].u - agents[i].c_step * (len(paths[j]) - 1)
            if w_i_if_j - Wi[i] > epsilon:
                return False
    return True


# 2. Max–Min Fairness 

def is_max_min_fair(candidate_paths: Dict[int, List[Tuple[int, int]]],
                    all_solutions: List[Tuple[Dict[int, List[Tuple[int, int]]], Tuple[int, ...]]],
                    agents) -> bool:
    """
    A solution is max-min fair if no other feasible solution improves
    the welfare of the least-well-off agent without decreasing the welfare
    of someone with equal or lower welfare.
    """
    n = len(agents)
    steps_cand = tuple(len(candidate_paths[i]) - 1 for i in range(n))
    W_cand = sorted(welfare_vector(steps_cand, agents))

    for alt_paths, alt_steps in all_solutions:
        W_alt = sorted(welfare_vector(alt_steps, agents))
        for i in range(n):
            if W_alt[i] > W_cand[i] and all(W_alt[j] >= W_cand[j] for j in range(i)):
                return False
    return True


# 3. Proportional Fairness 

def check_proportional_fairness(S: List[Tuple[Dict[int, List[Tuple[int, int]]], Tuple[int, ...]]],
                                candidate_paths: Dict[int, List[Tuple[int, int]]],
                                step_vector: Tuple[int, ...],
                                agents,
                                eps: float = 1e-9) -> bool:
    """
    A solution is proportionally fair if:
        Σ_i (W'_i - W_i) / W_i ≤ 0
    for all other feasible solutions W'.
    """
    Wi = welfare_vector(step_vector, agents)

    for (alt_paths, alt_steps) in S:
        if alt_paths == candidate_paths:
            continue
        Wp = welfare_vector(alt_steps, agents)
        score = 0.0
        for k in range(len(agents)):
            denom = Wi[k] if abs(Wi[k]) > eps else eps
            score += (Wp[k] - Wi[k]) / denom
        if score > 0: 
            return False
    return True
