import time
import random
import csv
import gc
import os
from typing import List, Tuple

from agent import Agent
from a_star import a_star
from utils import read_map, create_graph_from_map
from visualize import visualize_paths, visualize_paths_time
from fair_icts import search


def pick_random_positions(free_cells: List[Tuple[int,int]], num_agents: int):
    """Randomly pick unique start and goal positions for all agents."""
    starts, goals = [], []
    used = set()

    for _ in range(num_agents):
        while True:
            s = random.choice(free_cells)
            g = random.choice(free_cells)
            if s != g and s not in used and g not in used:
                starts.append(s)
                goals.append(g)
                used.add(s)
                used.add(g)
                break
    return starts, goals


def run_experiment(grid_file: str,
                   agent_counts: List[int],
                   num_runs: int,
                   time_limit: float,
                   epsilon: float,
                   out_file: str = "results.csv"):

    results = []
    grid = read_map(grid_file)
    graph = create_graph_from_map(grid)
    free_cells = [(x, y) for x in range(len(grid)) for y in range(len(grid[0])) if grid[x][y] == '.']

    # Write header only if file does not exist or is empty
    write_header = not os.path.exists(out_file) or os.path.getsize(out_file) == 0
    with open(out_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["num_agents", "success_fraction", "avg_runtime", "solution_obtained", "depth_found"])

        for num_agents in agent_counts:
            successes = 0
            total_runtime = 0.0
            depths = []
            found_solution_overall = False

            for run in range(num_runs):
                try:
                    starts, goals = pick_random_positions(free_cells, num_agents)
                except IndexError:
                    print(f"Not enough free cells for {num_agents} agents.")
                    break

                agents = []
                valid_setup = True

                for i in range(num_agents):
                    path = a_star(grid, starts[i], goals[i], c_step=1)
                    if path is None or len(path) < 2:
                        valid_setup = False
                        break
                    dist = len(path) - 1
                    u = random.uniform(0.001, 1)
                    c_step = random.uniform(1e-6, max(1e-6, u / dist))
                    agents.append(Agent(i, starts[i], goals[i], u=u, c_step=c_step))

                if not valid_setup:
                    print(f"Run {run}: Cannot create valid agent setup. Skipping.")
                    continue

                start_time = time.time()
                run_solutions = None
                depth_found = 0

                try:
                    deadline = time.time() + time_limit
                    result = search( # this is for Fair-ICTS, call fair_cbs() function from fair_cbs.py for Fair-CBS
                        graph, grid, agents,
                        epsilon=epsilon,
                        delta=1,
                        use_envy=True,
                        use_proportional=True,
                        use_maxmin=True,
                        progress_cutoff=0.001,
                        deadline=deadline
                    )
                    if result is not None:
                        run_solutions, depth_found = result

                except TimeoutError:
                    print(f"Run {run}: Timeout reached.")
                    result = None
                except Exception as e:
                    print(f"Run {run}: Error during search: {e}")
                    result = None

                runtime = time.time() - start_time
                total_runtime += runtime

                if runtime <= time_limit and run_solutions is not None:
                    depths.append(depth_found)
                    successes += 1
                    found_solution_overall = True
                    print(f"Run {run}: Found solution.")

                    # visualize the first solution
                    visualize_paths_time(grid, agents, run_solutions, save_path=f"paths_{num_agents}.png")

                # Clean up to free memory
                del agents, run_solutions
                gc.collect()

            success_fraction = successes / num_runs
            avg_runtime = total_runtime / num_runs
            avg_depth = sum(depths) / len(depths) if depths else 0
            solution_obtained = 1 if found_solution_overall else 0

            print(f"[n={num_agents}] success={success_fraction:.2f}, avg_runtime={avg_runtime:.2f}s, depth={avg_depth:.2f}")

            results.append((num_agents, success_fraction, avg_runtime, solution_obtained, avg_depth))
            writer.writerow([num_agents, success_fraction, avg_runtime, solution_obtained, avg_depth])
            f.flush()

    return results


if __name__ == "__main__":
    agent_counts = [2, 4, 6, 8, 10]
    results = run_experiment(
        grid_file=r"path_to_map_file",
        agent_counts=agent_counts,
        num_runs=100,
        time_limit=300.0,
        epsilon=0.05,
        out_file="results.csv"
    )
0
