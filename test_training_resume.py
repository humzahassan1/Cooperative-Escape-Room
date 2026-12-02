import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import role_ppo
from environment import random_room


class TrainingRecoveryTests(unittest.TestCase):
    def test_experiment_selects_recovery_before_old_final_model(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            def action():
                return role_ppo.experiment_action(folder, 7, True, 32)

            self.assertEqual(action(), 'train')
            (folder / 'training.json').write_text('[]')
            self.assertEqual(action(), 'restart from legacy log')
            config = dict(seed=7, communication=True, total_steps=32)
            torch.save(dict(config=config, steps=16), folder / 'checkpoint.pt')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                action()
            torch.save(dict(config=config, steps=32), folder / 'checkpoint.pt')
            self.assertEqual(action(), 'reuse')
            torch.save(dict(config=config, steps=16), folder / 'training_state.pt')
            self.assertEqual(action(), 'resume')
            with self.assertRaisesRegex(ValueError, 'different training configuration'):
                role_ppo.experiment_action(folder, 7, False, 32)

    def test_preview_writes_nothing_and_launches_no_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'runs'
            with patch.object(role_ppo, 'ROOT', root), patch.object(role_ppo, 'train') as train:
                role_ppo.experiment(plan=True)
                train.assert_not_called()
            self.assertFalse(root.exists())

    def test_interrupted_update_resumes_exactly(self):
        config = random_room(42)
        config['max_steps'] = 5
        options = dict(seed=7, steps=48, num_envs=2, rollout=8, layouts=[config],
                       periodic_eval=False, final_eval=False)
        with tempfile.TemporaryDirectory() as folder:
            full, recovered = [Path(folder) / name for name in ('full', 'recovered')]
            role_ppo.train(full, **options)
            save = role_ppo.atomic_save

            def interrupt(payload, path):
                if payload.get('iteration') == 2:
                    raise InterruptedError()
                save(payload, path)

            with patch.object(role_ppo, 'atomic_save', interrupt), self.assertRaises(InterruptedError):
                role_ppo.train(recovered, **options)
            with self.assertRaises(ValueError):
                role_ppo.train(recovered, **dict(options, seed=8), resume=True)
            role_ppo.train(recovered, **options, resume=True)
            first, _ = role_ppo.load_role(full / 'checkpoint.pt')
            second, _ = role_ppo.load_role(recovered / 'checkpoint.pt')
            self.assertTrue(all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items()))
            histories = []
            for directory in (full, recovered):
                rows = json.loads((directory / 'training.json').read_text())
                for row in rows:
                    del row['elapsed_seconds']
                histories.append(rows)
            self.assertEqual(*histories)
