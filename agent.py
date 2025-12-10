import heapq
from typing import List, Tuple, Set, Optional, Dict
from collections import deque

class Agent:
    def __init__(self, id: int, start: Tuple[int, int], goal: Tuple[int, int], u: float, c_step: float):
        self.id = id
        self.start = start
        self.goal = goal
        self.u = u
        self.c_step = c_step