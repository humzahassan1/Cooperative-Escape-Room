"""Optional joint route planner for the Sunken Vault's learned goal controller."""
from collections import deque
from functools import lru_cache

import numpy as np

from options_rl import Controller, IDS, MOVES


@lru_cache(maxsize=512)
def route(start, targets, blocked):
    """Return synchronized actions to occupy both destinations before unlocking."""
    walkable = {(x, y) for x in range(1, 8) for y in range(1, 6)} - blocked
    neighbors = {
        cell: [(action, (cell[0] + dx, cell[1] + dy))
               for action, (dx, dy) in enumerate(MOVES[:5])
               if (cell[0] + dx, cell[1] + dy) in walkable]
        for cell in walkable
    }
    queue = deque([start])
    parent = {start: None}
    while queue:
        state = queue.popleft()
        if state == targets:
            path = {}
            while parent[state] is not None:
                previous, moves = parent[state]
                path[previous] = moves
                state = previous
            return path
        for a, p in neighbors[state[0]]:
            for b, q in neighbors[state[1]]:
                new = (p, q)
                if p == q or new == state[::-1] or new in parent:
                    continue
                parent[new] = state, (a, b)
                queue.append(new)
    return {}


class CoordinatedController(Controller):
    """Keep the frozen policy choices and coordinate travel to its locked-phase goals."""

    def __init__(self, tables, channel=True):
        super().__init__(tables, channel)
        self.path = {}
        self.signature = None

    def act(self, obs, walls):
        actions = super().act(obs, walls)
        a, b = obs["A"], obs["B"]
        if a[12] or a[15] == 1:
            return actions
        points = [tuple(p) for p in np.rint(a[:12].reshape(6, 2) * [8, 6]).astype(int)]
        start = tuple(points[:2])
        clue = int(a[16:18].argmax())
        received = int(b[-3:].argmax()) if self.channel else 0
        targets = (points[2 + self.tables[1][clue].argmax()],
                   points[2 + self.tables[2][received].argmax()])
        blocked = frozenset(map(tuple, walls)) | {points[5]}
        if start == targets or any(t in blocked for t in targets) or targets[0] == targets[1]:
            return actions
        signature = targets, blocked
        if signature != self.signature or start not in self.path:
            self.path = route(start, targets, blocked)
            self.signature = signature
        if start in self.path:
            return {agent: (move, actions[agent][1])
                    for agent, move in zip(IDS, self.path[start])}
        return actions

