"""Train seeds 10 through 29 and test each team's sender with the seed-7 receiver."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from options_rl import evaluate, random_room, train


def run(reference_path, output):
    reference = json.loads(reference_path.read_text())['tables']
    rooms = [random_room(seed) for seed in range(17000, 17100)]
    # Greedy evaluation uses only the maximizing entries in each policy table.
    cache = {}

    def escapes(tables):
        key = tuple(tuple(np.argmax(table, axis=1)) for table in tables)
        if key not in cache:
            cache[key] = evaluate(tables, rooms, 'normal')['escapes']
        return cache[key]

    with output.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'symbol_clue1', 'symbol_clue2', 'own_team_escapes',
                         'with_seed7_receiver_escapes', 'episodes_per_condition'])
        for seed in range(10, 30):
            tables = train(seed, True)
            paired = [tables[0], tables[1], reference[2], tables[3], reference[4]]
            writer.writerow([seed, *(np.argmax(tables[0], axis=1) + 1),
                             escapes(tables), escapes(paired), 2 * len(rooms)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=Path(__file__).parent / 'runs/options/seed7_comm.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.out)
