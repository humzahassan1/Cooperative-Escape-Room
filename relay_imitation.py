"""Fit a shared nearest-neighbor movement policy to Relay Chamber demonstrations."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from environment import IDS
from relay_room import RelayRoom


def canonical(observation):
    board = observation[:441].reshape(7, 7, 9)
    reflected = bool(board[2, :, :4].any())
    if reflected:
        board = board[:, :, ::-1]
    # Separate the positions of moving objects from their presence.
    features = []
    for layer in (1, 2, 5, 6):
        y, x = np.nonzero(board[layer])
        features.extend((int(x[0]), int(y[0]), 4) if len(x) else (0, 0, 0))
    # The socket position guides its carrier on the receiving side.
    # Its vertical coordinate otherwise varies independently of this agent's task.
    if not observation[441] or features[6] <= 4:
        features[4] = 0
    features.extend(8 * observation[441:446])
    return np.asarray(features, dtype=np.float32), reflected


def mirror_move(move, reflected):
    return 5 - move if reflected and move in (2, 3) else move


def configurations():
    """One representative seed for every combination in the current generator."""
    cases = {}
    for seed in itertools.count():
        room = RelayRoom(seed)
        key = (room.fuse[0], room.fuse[1], room.socket[1], room.pos[0][0])
        cases.setdefault(key, seed)
        if len(cases) == 16:
            return cases


class RelayImitation:
    def __init__(self, features, moves):
        self.features = features
        self.moves = moves

    def act(self, observations):
        actions = {}
        for name in IDS:
            feature, reflected = canonical(observations[name])
            distance = np.square(self.features - feature).sum(axis=1)
            move = int(self.moves[distance.argmin()])
            actions[name] = (mirror_move(move, reflected), 0)
        return actions

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['features'], data['moves'])


def fit(seeds):
    examples = {}
    for seed in seeds:
        room = RelayRoom(seed)
        while not room.done:
            actions = room.reference_actions()
            observations = room.observations()
            for name in IDS:
                feature, reflected = canonical(observations[name])
                key = tuple(feature)
                move = mirror_move(actions[name][0], reflected)
                counts = examples.setdefault(key, np.zeros(7, dtype=int))
                counts[move] += 1
            room.step(actions)
    return RelayImitation(np.array(list(examples)), np.array([v.argmax() for v in examples.values()]))


def escaped(policy, seed):
    room = RelayRoom(seed)
    while not room.done:
        room.step(policy.act(room.observations()))
    return room.outcome == 'success'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cases = configurations()
    training = [seed for (_, fuse_y, socket_y, _), seed in cases.items() if (fuse_y, socket_y) != (5, 5)]
    heldout = sorted(set(cases.values()) - set(training))
    policy = fit(training)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, features=policy.features, moves=policy.moves)
    for label, seeds in [('demonstrated', training), ('held out', heldout)]:
        print(f'{label}: {sum(escaped(policy, seed) for seed in seeds)}/{len(seeds)} escapes')
