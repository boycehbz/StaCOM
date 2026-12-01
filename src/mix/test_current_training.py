import fcntl
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mix import current_training, train
from utils.storage import write_json


class CurrentTrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)/'project'
        self.root = Path(tmp.name)/'weights'
        for module in (train, current_training):
            mock = patch.object(module, 'ROOT', self.project)
            mock.start()
            self.addCleanup(mock.stop)
        self.args = SimpleNamespace(model_dir=self.root, resume=False, print_plan=False,
                                    touch_epochs=2, motion_epochs=3, touch_batch_size=None, lr=None, worker=None)
        self.current = self.root/'current'

    def train(self, text, *, fail=False, approved=True):
        def execute(plan, work, *, pass_fds):
            self.assertEqual(len(pass_fds), 1)
            write_json(work/'pipeline_plan.json', plan)
            touch, motion = (Path(plan[key]) for key in ('touch_output', 'motion_output'))
            touch.mkdir(exist_ok=True)
            (touch/'best.pkl').write_text(text)
            if fail:
                raise RuntimeError('interrupted')
            command = plan['stages'][-1]['command']
            self.assertEqual(command[command.index('--contact-checkpoint')+1], str(touch/'best.pkl'))
            motion.mkdir(exist_ok=True)
            (motion/'latest.pkl').write_text(text + ' latest')
            (motion/'best_candidate.pkl').write_text(text + ' candidate')
            if approved:
                (motion/'best.pkl').write_text(text + ' best')
            write_json(motion/'status.json', {'status': 'complete', 'epochs': 3})

        with patch.object(current_training, 'execute', execute), redirect_stdout(io.StringIO()):
            current_training.train_current(self.args)

    def test_replacement_and_resume(self):
        self.train('first')
        previous = self.current.resolve(strict=True)
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.train('second', fail=True)
        self.assertEqual((self.current/'touch/best.pkl').read_text(), 'first')
        self.assertEqual((self.current/'motion/best.pkl').read_text(), 'first best')
        self.args.resume = True
        self.train('second')
        self.assertEqual((self.current/'touch/best.pkl').read_text(), 'second')
        self.assertEqual((self.current/'motion/best.pkl').read_text(), 'second best')
        self.assertFalse(previous.exists())
        self.assertFalse((self.project/'output/mix_result/pipelines/.current'/previous.name).exists())

    def test_fresh_retry_and_named_result(self):
        named, _ = train.build_plan('named', model_dir=self.root)
        archived = Path(named['motion_output'])/'latest.pkl'
        archived.parent.mkdir(parents=True)
        archived.write_text('named')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.train('unfinished', fail=True)
        self.assertFalse(self.current.exists())
        self.train('fresh')
        self.train('newest')
        self.assertEqual(archived.read_text(), 'named')
        self.assertEqual((self.current/'touch/best.pkl').read_text(), 'newest')
        self.assertEqual(len(list(self.current.parent.glob('.stacom-training/*/.stacom-run'))), 1)

    def test_resume_keeps_custom_training_options_after_contact_completion(self):
        plan, work = train.build_plan('custom', model_dir=self.root, touch_batch_size=2, learning_rate=0.0003)
        write_json(work/'pipeline_plan.json', plan)
        write_json(Path(plan['touch_output'])/'summary.json', {'status': 'complete'})
        resumed, _ = train.build_plan('custom', resume=True)
        stages = {s['name']: s for s in resumed['stages']}
        self.assertNotIn('touch_train', stages)
        motion = stages['motion_train']['command']
        self.assertEqual(float(motion[motion.index('--learning-rate') + 1]), 0.0003)
        self.assertEqual(resumed['touch_batch_size'], 2)
        with self.assertRaisesRegex(ValueError, 'original contact batch size and learning rate'):
            train.build_plan('custom', resume=True, learning_rate=0.0001)

    def test_motion_without_approved_best_preserves_the_pair(self):
        self.train('first')
        previous = self.current.resolve(strict=True)
        with self.assertRaisesRegex(FileNotFoundError, 'motion/best.pkl'):
            self.train('second', approved=False)
        self.assertEqual(self.current.resolve(strict=True), previous)
        self.assertEqual((self.current/'touch/best.pkl').read_text(), 'first')
        self.assertEqual((self.current/'motion/best.pkl').read_text(), 'first best')

    def test_resume_checks_best_before_finishing_cleanup(self):
        self.train('first')
        generation = self.current.resolve()
        pending = generation.parent/'pending.json'
        write_json(pending, {'generation': generation.name})
        (generation/'motion/best.pkl').write_bytes(b'')
        self.args.resume = True
        with self.assertRaisesRegex(FileNotFoundError, 'motion/best.pkl'):
            self.train('unused')
        self.assertTrue(pending.is_file())

    def test_preview_and_concurrent_launch(self):
        self.args.print_plan = True
        with redirect_stdout(io.StringIO()) as stdout:
            current_training.train_current(self.args)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan['result_dir'], str(self.current))
        stages = [s['name'] for s in plan['stages']]
        self.assertEqual(stages[:4], ['prepare_contacts', 'touch_train', 'contact_completion', 'prepare_windows'])
        self.assertEqual(stages[-1], 'motion_train')
        self.assertFalse(self.root.exists())
        self.args.print_plan = False
        store = self.root/'.stacom-training'
        store.mkdir(parents=True)
        with (store/'training.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.train('concurrent')
        self.assertFalse((store/'pending.json').exists())
