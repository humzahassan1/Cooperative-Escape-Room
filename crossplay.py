"""Pair frozen Sunken Vault senders and receivers across training seeds."""
import argparse
import csv
import json
from pathlib import Path

from options_rl import evaluate, random_room


def crossplay(directory):
    policies = {seed: json.loads((directory / f'seed{seed}_comm.json').read_text())['tables']
                for seed in (7, 8, 9)}
    rooms = [random_room(seed) for seed in range(17000, 17100)]
    rows = []
    for sender, a in policies.items():
        for receiver, b in policies.items():
            # Symbol, A locked goal, B locked goal, A exit goal, B exit goal.
            pair = [a[0], a[1], b[2], a[3], b[4]]
            for mode in ('normal', 'swapped'):
                rows.append(dict(sender=sender, receiver=receiver, mode=mode,
                                 **evaluate(pair, rooms, mode)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policies', type=Path, default=Path(__file__).parent / 'runs/options')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = crossplay(args.policies)
    with args.out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
