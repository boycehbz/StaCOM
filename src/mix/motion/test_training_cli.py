import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from utils.storage import periodic_snapshot
from mix.motion import training_cli
from mix.motion.batching import WindowGradients, load_windows


class MotionTrainingTest(unittest.TestCase):
    def test_motion_command_and_publication(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'my data'
            data.mkdir()
            checkpoint = root/'contact.pkl'
            checkpoint.write_bytes(b'fixed')
            args = ['main.py', '--data_folder', str(data), '--contact', str(checkpoint),
                    '--output', str(root/'results'), '--epoch', '12']
            with patch('sys.argv', args + ['--print-plan']), redirect_stdout(io.StringIO()) as stdout:
                training_cli.main()
            plan = json.loads(stdout.getvalue())
            commands = {s['name']: s['command'] for s in plan['stages']}
            self.assertEqual(list(commands)[:3], ['prepare_contacts', 'prepare_windows', 'mixed_windows'])
            self.assertNotIn('touch_train', commands)
            self.assertNotIn('contact_completion', commands)
            motion = commands['motion_train']
            for flag, expected in [('--epochs', '12'), ('--batch-size', '1'), ('--worker', '0'),
                                   ('--contact-checkpoint', str(checkpoint))]:
                self.assertEqual(motion[motion.index(flag)+1], expected)
            self.assertEqual(plan['data_folder'], str(data))
            self.assertFalse((root/'results').exists())

            def train(plan, work, **kwargs):
                (work/'model').mkdir()
                (work/'model/best.pkl').write_bytes(b'motion')
                (work/'model/epoch_005.pkl').write_bytes(b'fifth epoch')

            with patch('sys.argv', args), patch.object(training_cli, 'execute', train), redirect_stdout(io.StringIO()):
                training_cli.main()
            self.assertEqual(Path(plan['result']).read_bytes(), b'motion')
            self.assertEqual(checkpoint.read_bytes(), b'fixed')
            self.assertEqual((Path(plan['result']).parent/'epoch_005.pkl').read_bytes(), b'fifth epoch')

    def test_keep_every_fifth_epoch_when_latest_is_replaced(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            latest = root/'latest.pkl'
            for epoch in range(1, 32):
                temporary = root/'next'
                temporary.write_text(str(epoch))
                temporary.replace(latest)
                periodic_snapshot(latest, epoch)
            self.assertEqual({p.name: p.read_text() for p in root.glob('epoch_*.pkl')},
                             {f'epoch_{e:03d}.pkl': str(e) for e in range(5, 31, 5)})

    def test_batch_accumulation_and_mid_batch_restart(self):
        p = torch.nn.Parameter(torch.tensor(5.))
        opt = torch.optim.SGD([p], lr=1.)
        batch = WindowGradients(opt, 2)
        p.grad = torch.tensor(1.)
        batch.step()
        self.assertEqual(p.item(), 5.)
        resumed = WindowGradients(opt, 2)
        resumed.load_state_dict(batch.state_dict())
        p.grad = torch.tensor(3.)
        resumed.step()
        self.assertEqual(p.item(), 3.)
        p.grad = torch.tensor(1.)
        resumed.step()
        resumed.flush()
        self.assertEqual(p.item(), 2.)

    def test_worker_order_matches_sequential_order(self):
        train = {'core4d': {'pairs': [10, 11]}, 'omomo': {'pairs': [20, 21]}}
        order = [('core4d', 1, None), ('omomo', 0, 1), ('core4d', 0, None)]
        for workers in (0, 2):
            self.assertEqual(list(load_windows(train, order, workers)), [11, 20, 10])
