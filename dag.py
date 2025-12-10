from typing import Dict, List, Tuple
from collections import deque
from agent import Agent

class DAGNode:
    __slots__ = ("pos", "time", "steps", "children", "parent")
    def __init__(self, pos, time, steps, parent=None):
        self.pos = pos
        self.time = time
        self.steps = steps
        self.children: List["DAGNode"] = []
        self.parent = parent

class JointDAGNode:
    __slots__ = ("positions", "time", "steps", "children", "parent")
    def __init__(self, positions, time, steps, parent=None):
        self.positions = positions
        self.time = time
        self.steps = steps
        self.children: List["JointDAGNode"] = []
        self.parent = parent


# Build DAG for one agent
def build_agent_dag(graph: Dict[Tuple[int,int], List[Tuple[int,int]]],
                    agent: Agent,
                    path_steps: int) -> List[DAGNode]:
    root = DAGNode(agent.start, 0, 0)
    queue = deque([root])
    visited = {(agent.start, 0, 0)}
    dag_nodes = {(agent.start, 0, 0): root}

    while queue:
        current = queue.popleft()
        v, t, s = current.pos, current.time, current.steps

        if v == agent.goal:
            continue

        if s + 1 <= path_steps:
            # wait
            new_state = (v, t+1, s+1)
            if new_state not in visited:
                child = DAGNode(*new_state, parent=current)
                current.children.append(child)
                dag_nodes[new_state] = child
                queue.append(child)
                visited.add(new_state)

            # move
            for nbr in graph[v]:
                new_state = (nbr, t+1, s+1)
                if new_state not in visited:
                    child = DAGNode(*new_state, parent=current)
                    current.children.append(child)
                    dag_nodes[new_state] = child
                    queue.append(child)
                    visited.add(new_state)

    # prune dead branches
    stack = [n for n in dag_nodes.values() if not n.children]
    while stack:
        node = stack.pop()
        if node.pos != agent.goal:
            if node.parent:
                try:
                    node.parent.children.remove(node)
                except ValueError:
                    pass
                if not node.parent.children:
                    stack.append(node.parent)
            dag_nodes.pop((node.pos, node.time, node.steps), None)

    return list(dag_nodes.values())


def reconstruct_path(node: DAGNode) -> List[Tuple[int,int]]:
    path = []
    while node:
        path.append(node.pos)
        node = node.parent
    return path[::-1]
