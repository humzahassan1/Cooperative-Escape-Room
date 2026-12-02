"""Replay a saved Sunken Vault policy and record where each escape attempt ends."""
import argparse
import csv
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Directory containing options_rl.py")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/options/seed7_comm.json"))
    parser.add_argument("--output", type=Path, default=Path("layout_audit.csv"))
    parser.add_argument("--coordinated", action="store_true", help="Use the joint route planner")
    parser.add_argument("--first-layout", type=int, default=17000, help="First of 100 consecutive layout seeds")
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from options_rl import Controller, EscapeRoom, random_room
    if args.coordinated:
        from coordinated_routes import CoordinatedController as Controller

    policy = json.loads((args.project / args.checkpoint).read_text())
    rows = []
    for seed in range(args.first_layout, args.first_layout + 100):
        config = random_room(seed)
        for clue in (0, 1):
            for mode in (("normal", "swapped", "silenced") if policy["channel"] else ("silenced",)):
                controller = Controller(policy["tables"], mode != "silenced")
                room = EscapeRoom(config=config)
                obs, _ = room.reset(0, clue=clue)
                unlock_step = None
                while not room.done:
                    actions = controller.act(obs, config.get("walls", ()))
                    if mode == "swapped":
                        move, symbol = actions["A"]
                        actions["A"] = move, 3 - symbol
                    obs, *_ = room.step(actions)
                    if room.unlocked and unlock_step is None:
                        unlock_step = room.steps
                rows.append(dict(layout=seed, clue=clue, mode=mode, outcome=room.outcome,
                                 unlock_step=unlock_step, final_step=room.steps))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
