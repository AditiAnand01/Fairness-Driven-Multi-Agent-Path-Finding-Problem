import heapq
from typing import List, Tuple, Optional, Set, Dict

class Node:
    def __init__(self, position: Tuple[int, int], g: float, h: float, parent=None, time=0):
        self.position = position
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent
        self.time = time

    def __lt__(self, other):
        return self.f < other.f

def heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    """ Manhattan distance heuristic for 4-neighbor grid """
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def a_star(grid: List[List[str]],
           start: Tuple[int, int],
           goal: Tuple[int, int],
           c_step: int,
           vertex_constraints: Set[Tuple[int, Tuple[int, int]]] = set(),
           edge_constraints: Set[Tuple[int, Tuple[Tuple[int, int], Tuple[int, int]]]] = set()
           ) -> Optional[List[Tuple[int, int]]]:


    open_list = []
    g_values: Dict[Tuple[Tuple[int, int], int], float] = {}
    
    start_node = Node(start, 0, heuristic(start, goal), None, 0)
    heapq.heappush(open_list, start_node)
    g_values[(start, 0)] = 0

    while open_list:
        current = heapq.heappop(open_list)

        # Goal reached
        if current.position == goal:
            path = []
            while current:
                path.append(current.position)
                current = current.parent
            return path[::-1]

        # Expand neighbors
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1), (0,0)]:  # 4-neighbors + wait
            x2, y2 = current.position[0] + dx, current.position[1] + dy
            if 0 <= x2 < len(grid) and 0 <= y2 < len(grid[0]) and grid[x2][y2] == '.':
                new_pos = (x2, y2)
                t_next = current.time + 1

                # Check vertex constraint
                if (t_next, new_pos) in vertex_constraints:
                    continue

                # Check edge constraint
                if (t_next, (current.position, new_pos)) in edge_constraints:
                    continue

                g_new = current.g + c_step
                state = (new_pos, t_next)

                if state not in g_values or g_new < g_values[state]:
                    g_values[state] = g_new
                    neighbor = Node(new_pos, g_new, heuristic(new_pos, goal), current, t_next)
                    heapq.heappush(open_list, neighbor)

    return None
