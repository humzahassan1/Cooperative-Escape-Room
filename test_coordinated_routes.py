import json
import unittest
from pathlib import Path

from coordinated_routes import CoordinatedController
from environment import EscapeRoom, random_room


class CoordinatedRouteTests(unittest.TestCase):
    def test_recovered_layout_preserves_message_dependence_across_resets(self):
        project = Path(__file__).resolve().parent
        policy = json.loads((project / "runs/options/seed7_comm.json").read_text())
        controller = CoordinatedController(policy["tables"])
        config = random_room(17009)
        for clue in (1, 0, 1):
            for mode, expected in (("normal", "success"), ("swapped", "wrong switch"),
                                   ("silenced", "timeout")):
                with self.subTest(clue=clue, mode=mode):
                    room = EscapeRoom(communication=mode != "silenced", config=config)
                    obs, _ = room.reset(0, clue=clue)
                    while not room.done:
                        actions = controller.act(obs, config["walls"])
                        if mode == "swapped":
                            move, symbol = actions["A"]
                            actions["A"] = move, 3 - symbol
                        obs, *_ = room.step(actions)
                    self.assertEqual(room.outcome, expected)
