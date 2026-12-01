"""Durable, checked touch -> refreshed contact cache -> fresh motion handoff."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from mix.paths import rebase, source_environment
from utils.io import ROOT, now, sha256, write_json


def run_stage(name, command, directory, *, pass_fds=(), env=None):
    """Wait for the actual child exit code, retaining logs and its PID."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / (name + '.log')
    started = time.monotonic()
    with log_path.open('a', encoding='utf-8', buffering=1) as log:
        child = subprocess.Popen(command, cwd=ROOT, stdout=log, pass_fds=pass_fds, env=env,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        write_json(directory / 'pipeline_status.json', dict(
            status='running', stage=name, pipeline_pid=os.getpid(),
            child_pid=child.pid, command=command, log=str(log_path), time=now()))

        def terminate(signum, frame):
            # Popen.wait holds a non-reentrant lock. Reap after unwinding it.
            raise KeyboardInterrupt('Pipeline stopped; downstream training was not launched')

        previous = {s: signal.signal(s, terminate) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            code = child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            child.wait()
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    record = dict(stage=name, command=command, exit_code=code,
                  seconds=time.monotonic() - started, completed=now(), log=str(log_path))
    write_json(directory / (name + '_receipt.json'), record)
    if code != 0:
        raise RuntimeError(f'{name} exited with {code}; see {log_path}')
    print('STAGE_COMPLETE', name, flush=True)
    return record


def check_touch_completion(output, epochs):
    """A best checkpoint alone is insufficient: the requested run must finish."""
    import torch
    from model.contact import load_checkpoint
    output = Path(output)
    status = json.loads((output / 'status.json').read_text())
    summary = json.loads((output / 'summary.json').read_text())
    if status.get('status') != 'complete' or status.get('epochs') != epochs:
        raise ValueError('Contact training did not complete the requested epochs')
    checkpoint = Path(rebase(summary['checkpoint'])).resolve()
    if checkpoint.parent != output.resolve():
        raise ValueError('Contact handoff points outside this MIX run')
    digest = sha256(checkpoint)
    if summary.get('checkpoint_sha256') != digest:
        raise ValueError('Contact checkpoint hash does not match completion summary')
    model, saved = load_checkpoint(checkpoint, 'cpu')
    if (saved.get('config', {}).get('dry_run', False) or saved.get('smoke', False)
            or saved.get('config', {}).get('smoke_windows', 0)):
        raise ValueError('A smoke checkpoint cannot start formal motion training')
    config = saved.get('config', {})
    if (config.get('initialization') != 'random' or not summary.get('from_scratch')
            or config.get('epochs') != epochs or summary.get('epochs') != epochs):
        raise ValueError('Contact receipt does not describe the requested fresh MIX run')
    if saved['model_config'].get('fps') != 15 or summary.get('fps') != 15:
        raise ValueError('Contact and motion must share the physical 15fps clock')
    if saved['epoch'] != summary.get('selected_epoch') or not 1 <= saved['epoch'] <= epochs:
        raise ValueError('Selected contact checkpoint epoch does not match its receipt')
    if not all(torch.isfinite(v).all() for v in model.state_dict().values() if v.is_floating_point()):
        raise ValueError('Nonfinite contact parameters')
    return dict(passed=True, path=str(checkpoint), sha256=digest,
                selected_epoch=saved['epoch'], completed_epochs=epochs, checked=now())


def execute(plan, directory, contact_gate=check_touch_completion, *, pass_fds=()):
    """The plan is a list of argument arrays, never shell-interpolated code."""
    directory = Path(directory)
    env = dict(source_environment(), STACOM_DATA_FOLDER=str(plan.get('data_folder', ROOT / 'data')))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(directory / 'pipeline_plan.json', plan)
        stage = 'initializing'
        try:
            for spec in plan['stages']:
                stage = spec['name']
                if stage == 'contact_completion':
                    gate = contact_gate(plan['touch_output'], plan['touch_epochs'])
                    write_json(directory / 'contact_gate.json', gate)
                else:
                    run_stage(stage, spec['command'], directory, pass_fds=pass_fds, env=env)
            write_json(directory / 'pipeline_status.json', dict(
                status='complete', stage='complete', time=now(), pipeline_pid=os.getpid()))
        except BaseException as error:
            write_json(directory / 'pipeline_status.json', dict(
                status='failed', stage=stage, error=repr(error), time=now(),
                downstream_blocked=True, pipeline_pid=os.getpid()))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if a.launch:
        a.output.mkdir(parents=True, exist_ok=True)
        status_path = a.output / 'pipeline_status.json'
        if status_path.exists():
            raise FileExistsError('Use a fresh pipeline directory; existing status must not be overwritten')
        command = [sys.executable, '-u', '-m', 'mix.pipeline', '--plan', str(a.plan.resolve()),
                   '--output', str(a.output.resolve())]
        env = dict(source_environment(), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', PYOPENGL_PLATFORM='egl', PYTHONUNBUFFERED='1')
        with (a.output / 'pipeline.log').open('a', encoding='utf-8') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        write_json(a.output / 'launch.json', dict(pid=child.pid, command=command, time=now()))
        print(json.dumps(dict(pid=child.pid, status=str(status_path)), ensure_ascii=False))
    else:
        execute(plan, a.output)


if __name__ == '__main__':
    main()
