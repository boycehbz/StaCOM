"""Publish a completed contact/motion training run at one stable directory."""
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4

from mix.paths import ROOT
from mix.pipeline import execute
from mix.train import build_plan
from utils.storage import write_json


def check_best_pair(generation):
    for stage in ('touch', 'motion'):
        checkpoint = generation/stage/'best.pkl'
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f'Missing or empty best checkpoint: {checkpoint}')


def discard_old_runs(store, keep):
    for folder in store.iterdir():
        if not re.fullmatch(r'[0-9a-f]{32}', folder.name) or folder.name in keep:
            continue
        if folder.is_symlink() or not (folder/'.stacom-run').is_file():
            continue
        # The model directory is removed last so an interrupted cleanup can be retried.
        for parent in (ROOT/'output/mix_result/pipelines/.current', ROOT/'output/qualityReport/mix/.current', store):
            path = parent/folder.name
            if path.exists():
                shutil.rmtree(path)


def run(args, root, store, *, pass_fds=()):
    current = root/'current'
    previous = None
    if current.is_symlink():
        target = current.readlink()
        if target.parent != Path(store.name) or not re.fullmatch(r'[0-9a-f]{32}', target.name):
            raise ValueError(f'Unrecognized current training link: {current} -> {target}')
        previous = target.name
    elif current.exists():
        raise FileExistsError(f'Cannot replace existing directory or file: {current}')

    pending = store/'pending.json'
    if args.resume:
        if not pending.is_file():
            raise ValueError(f'No interrupted default training in {root}')
        name = json.loads(pending.read_text())['generation']
        if not isinstance(name, str) or not re.fullmatch(r'[0-9a-f]{32}', name):
            raise ValueError(f'Invalid training generation in {pending}')
        if name == previous:
            # The link was committed just before an interrupted cleanup.
            check_best_pair(store/name)
            if args.print_plan:
                print(json.dumps({'result_dir': str(current), 'status': 'complete', 'stages': []}, indent=2))
                return
            discard_old_runs(store, {name})
            pending.unlink()
            print(f'Completed training result: {current}')
            return
    else:
        name = uuid4().hex

    generation = store/name
    plan, work = build_plan(name, args.touch_epochs, args.motion_epochs, args.resume,
                            model_dir=root, generation_dir=generation,
                            touch_batch_size=args.touch_batch_size, learning_rate=args.lr, workers=args.worker)
    plan['result_dir'] = str(current)
    if args.print_plan:
        print(json.dumps(plan, indent=2))
        return
    generation.mkdir(exist_ok=args.resume)
    (generation/'.stacom-run').touch()
    write_json(pending, {'generation': name})
    discard_old_runs(store, {name, previous})
    print(f'Training log directory: {work}\nFinal model directory: {current}', flush=True)
    receipt = work/'pipeline_status.json'
    completed = args.resume and receipt.is_file() and json.loads(receipt.read_text()).get('status') == 'complete'
    if not completed:
        execute(plan, work, pass_fds=pass_fds)
    motion = generation/'motion'
    status = json.loads((motion/'status.json').read_text())
    if status.get('status') != 'complete' or status.get('epochs') != args.motion_epochs:
        raise RuntimeError(f'Motion training has not completed the requested epochs: {motion}')
    check_best_pair(generation)
    link = store/'next'
    link.unlink(missing_ok=True)
    link.symlink_to(generation.relative_to(root), target_is_directory=True)
    os.replace(link, current)
    discard_old_runs(store, {name})
    pending.unlink()
    print(f'Completed training result: {current}', flush=True)


def train_current(args):
    root = (args.model_dir or ROOT/'output/mix_result').expanduser().resolve()
    store = root/'.stacom-training'
    if args.print_plan:
        run(args, root, store)
        return
    store.mkdir(parents=True, exist_ok=True)
    with (store/'training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BlockingIOError(f'Training is already active in {root}') from error
        # The writer keeps the lock even if the parent process is killed.
        run(args, root, store, pass_fds=(lock.fileno(),))
