import heapq
from typing import List, Tuple, Set, Optional, Dict
from collections import deque

from a_star import a_star
from agent import Agent

class ICTNode:
    def __init__(self, steps: Tuple[int, ...]):
        self.steps = steps
        self.children: List["ICTNode"] = []

def create_ICT(grid: List[List[str]], agents: List[Agent], delta: int) -> ICTNode:
    root_steps = []
    for agent in agents:
        path = a_star(grid, agent.start, agent.goal, c_step=1)  # 1 step per move
        if path is None:
            raise ValueError(f"No path for agent {agent.id}")
        root_steps.append(len(path) - 1)  # number of steps 

    root = ICTNode(tuple(root_steps))
    seen = {root.steps}
    queue = deque([(root, 0)])

    while queue:
        node, depth = queue.popleft()
        if depth >= delta:
            continue
        for i, agent in enumerate(agents):
            new_steps = list(node.steps)
            new_steps[i] += 1
            new_tuple = tuple(new_steps)
            if new_tuple not in seen:
                child = ICTNode(new_tuple)
                node.children.append(child)
                queue.append((child, depth + 1))
                seen.add(new_tuple)

    return root

