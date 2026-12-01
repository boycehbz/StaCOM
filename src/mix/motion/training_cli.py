"""Train the motion model with a fixed contact predictor."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

from mix.paths import DATA_FOLDER, ROOT
from mix.pipeline import execute
from mix.train import motion_stages
from utils.storage import sha256, snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--data_folder', type=Path, default=DATA_FOLDER, help='Training dataset root')
    parser.add_argument('--epoch', '--motion-epochs', type=int, default=100, help='Motion training epochs')
    parser.add_argument('--batchsize', '-batchsize', type=int, default=1, help='Windows per motion optimizer update')
    parser.add_argument('--lr', type=float, default=1e-4, help='Base motion learning rate')
    parser.add_argument('--worker', type=int, default=0, help='Motion window loader processes')
    parser.add_argument('--output', '--model-dir', '-model-dir', type=Path, default=ROOT/'output/mix_result',
                        help='Result root for motion/best.pkl')
    parser.add_argument('--contact', type=Path, default=ROOT/'data/contact_best.pkl', help='Frozen contact checkpoint')
    parser.add_argument('--print-plan', action='store_true', help='Print the commands and exit')
    parser.add_argument('--resume', action='store_true', help='Continue interrupted motion training in this output')
    args = parser.parse_args()
    if args.epoch < 1 or args.batchsize < 1 or args.worker < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('epoch, batchsize and lr must be positive, lr finite, and worker nonnegative')
    data = args.data_folder.expanduser().resolve()
    checkpoint = args.contact.expanduser().resolve()
    if not data.is_dir() or not checkpoint.is_file():
        parser.error(f'Expected training data at {data} and a contact checkpoint at {checkpoint}')
    out = args.output.expanduser().resolve()
    work = out/'.motion-training'
    model = work/'model'
    digest = sha256(checkpoint)
    key = hashlib.sha256(os.fsencode(data) + b'\0' + digest.encode()).hexdigest()[:16]
    inputs = work/'inputs'/key
    result = out/'motion/best.pkl'
    config = dict(data_folder=str(data), contact_sha256=digest, epochs=args.epoch,
                  batch_size=args.batchsize, learning_rate=args.lr)

    def plan():
        stages = motion_stages(inputs, inputs/'teacher_report', checkpoint, model, args.epoch, args.lr,
                               resume=args.resume, reuse_teacher=True,
                               motion_args=('--batch-size', args.batchsize, '--worker', args.worker))
        prepare = dict(name='prepare_contacts', command=[sys.executable, '-u', '-m',
                       'preprocessing.prepare_training', 'contacts'])
        return dict(**config, result=str(result), stages=[prepare, *stages])

    if args.print_plan:
        print(json.dumps(plan(), indent=2))
        return
    work.mkdir(parents=True, exist_ok=True)
    with (work/'training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = work/'pipeline_plan.json'
        if args.resume:
            if not receipt.is_file():
                parser.error(f'No interrupted motion run in {out}')
            previous = json.loads(receipt.read_text())
            if not model.is_dir() and result.is_file() and (work/'pipeline_status.json').exists():
                if json.loads((work/'pipeline_status.json').read_text()).get('status') == 'complete':
                    parser.error('This motion run is already complete')
            if any(previous.get(k) != v for k, v in config.items()):
                parser.error('Resume with the original data, checkpoint, epochs, batchsize and lr')
        elif model.exists():
            parser.error(f'An unfinished motion run exists in {out}. Use --resume or choose another --output')
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ.setdefault(name, '2')
        execute(plan(), work, pass_fds=(lock.fileno(),))
        best = model/'best.pkl'
        if not best.is_file() or not best.stat().st_size:
            raise RuntimeError(f'Motion validation produced no best checkpoint in {model}')
        result.parent.mkdir(parents=True, exist_ok=True)
        for checkpoint in model.glob('epoch_[0-9]*.pkl'):
            snapshot(checkpoint, result.parent/checkpoint.name)
        # Keep the previous published checkpoint usable until the replacement is complete.
        snapshot(best, result)
        for checkpoint in result.parent.glob('epoch_[0-9]*.pkl'):
            if not (model/checkpoint.name).exists():
                checkpoint.unlink()
        shutil.rmtree(model)
        print(f'Motion checkpoint: {result}', flush=True)
