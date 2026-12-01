"""Run the contact and motion training pipeline in this checkout."""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

from mix.paths import ROOT, rebase
from mix.pipeline import execute


def motion_stages(work, report, checkpoint, motion, motion_epochs, lr, *, resume=False,
                  motion_module='mix.motion.train_relative_stance', motion_args=(), reuse_teacher=False):
    cache = work/'cache'
    flat = work/'cache_flatfoot_teacher'
    stages = []

    def stage(name, module, *args):
        stages.append(dict(name=name, command=[sys.executable, '-u', '-m', module, *map(str, args)]))

    if (resume or reuse_teacher) and (flat/'integrity.json').is_file():
        stage('verify_teacher','mix.motion.audit_data','--cache',flat,'--verify-only')
    else:
        stage('prepare_windows','preprocessing.prepare_training','windows')
        stage('mixed_windows','mix.motion.data','--output',cache)
        stage('training_priors','preprocessing.training_priors','--omomo-cache',cache/'omomo')
        stage('contact_predictions','mix.motion.data','--output',cache,'--refresh-only',
              '--contact-checkpoint',checkpoint)
        stage('audit_predictions','mix.motion.audit_data','--cache',cache,'--output',work/'cache_audit.json')
        stage('flatfoot_teacher','mix.motion.prepare_flatfoot_teacher','--cache',cache,'--output',flat,
              '--report',report)
    mode = ['--resume'] if resume and (motion/'latest.pkl').is_file() else []
    stage('motion_train',motion_module,'--epochs',motion_epochs,'--validate-every',5,'--learning-rate',lr,
          '--contact-checkpoint',checkpoint,'--core-cache',flat/'core','--omomo-cache',cache/'omomo',
          '--output',motion,*motion_args,*mode)
    return stages


def build_plan(run, touch_epochs=50, motion_epochs=100, resume=False, *, model_dir=None, generation_dir=None,
               touch_batch_size=None, learning_rate=None, workers=None):
    if Path(run).name != run or run in ('', '.', '..', 'cache', 'baseline'):
        raise ValueError('Choose a new run name, without a path separator')
    if not resume and re.search(r'(?i)(?:^|[^a-z0-9])(?:round|v)\d+(?:$|[^a-z0-9])', run):
        raise ValueError('Name the run for its purpose, dataset or date')
    default_root = ROOT/'output/mix_result'
    model_root = default_root if model_dir is None else Path(model_dir).expanduser().resolve()
    work = default_root/'pipelines'/run
    report = ROOT/'output/qualityReport/mix'/run/'flatfoot'
    if generation_dir is not None:
        work = default_root/'pipelines'/'.current'/run
        report = ROOT/'output/qualityReport/mix'/'.current'/run/'flatfoot'
    prior = work/'pipeline_plan.json'
    old = json.loads(prior.read_text()) if resume and prior.is_file() else None
    saved = old or {}
    batch_size = saved.get('touch_batch_size', 4) if touch_batch_size is None else touch_batch_size
    lr = saved.get('learning_rate', 1e-4) if learning_rate is None else learning_rate
    if workers is None:
        # Runs started before the worker option loaded contact batches in the main process.
        workers = saved.get('workers', 0) if old is not None else 6
    motion_module = 'mix.motion.train_relative_stance'
    if old is not None:
        saved_root = Path(rebase(old.get('model_dir', str(default_root)))).resolve()
        if model_dir is not None and model_root != saved_root:
            raise ValueError(f'Run {run} uses model directory {saved_root}. Resume with that directory.')
        model_root = saved_root
        if (old['touch_epochs'], old['motion_epochs']) != (touch_epochs, motion_epochs):
            raise ValueError('Resume with the original epoch schedule')
        if (batch_size, lr) != (old.get('touch_batch_size', 4), old.get('learning_rate', 1e-4)):
            raise ValueError('Resume with the original contact batch size and learning rate')
        command = next(s['command'] for s in old['stages'] if s['name'] == 'motion_train')
        motion_module = command[command.index('-m') + 1]
    touch = model_root/'touch'/run
    motion = model_root/'motion'/run
    if generation_dir is not None:
        touch = generation_dir/'touch'
        motion = generation_dir/'motion'
    if not resume and any(p.exists() for p in (touch, motion, work)):
        raise FileExistsError('Existing run. Choose --resume to continue it')
    if resume and old is None and (motion/'model_config.json').is_file():
        # A checkpoint trained without the role-specific head must resume with
        # the same parameters and optimizer groups, including pre-plan runs.
        config = json.loads((motion/'model_config.json').read_text())
        motion_module = ('mix.motion.train_relative_stance' if config.get('relative_stance_enabled')
                         else 'mix.motion.train')
    stages = []
    def stage(name, module, *args):
        stages.append(dict(name=name, command=[sys.executable, '-u', '-m', module, *map(str, args)]))
    stage('prepare_contacts','preprocessing.prepare_training','contacts')
    if not (resume and (touch/'summary.json').is_file()):
        mode = '--resume' if resume and (touch/'last.pkl').is_file() else '--from-scratch'
        stage('touch_train','mix.touch.train',mode,'--epochs',touch_epochs,'--output',touch,
              '--cache-root',ROOT/'output/mix_result/touch/cache','--batch-size',batch_size,'--learning-rate',lr,
              '--worker',workers)
    stages.append(dict(name='contact_completion'))
    stages.extend(motion_stages(work, report, touch/'best.pkl', motion, motion_epochs, lr,
                                resume=resume, motion_module=motion_module))
    return dict(model_dir=str(model_root), touch_output=str(touch), motion_output=str(motion), touch_epochs=touch_epochs,
                motion_epochs=motion_epochs, touch_batch_size=batch_size, learning_rate=lr, workers=workers, stages=stages), work


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', help='Keep a named run separately. The default updates the current training result.')
    p.add_argument('--output', dest='model_dir', type=Path, metavar='DIR',
                   help='Training result root (default: output/mix_result). The current pair is saved under DIR/current/.')
    p.add_argument('-model-dir', '--model-dir', dest='model_dir', type=Path, help=argparse.SUPPRESS)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--print-plan', action='store_true')
    p.add_argument('--touch-epochs', type=int, default=50, help='Contact training epochs (default: 50)')
    p.add_argument('--motion-epochs', type=int, default=100, help='Motion training epochs (default: 100)')
    p.add_argument('--batchsize', '-batchsize', '--touch-batch-size', type=int, dest='touch_batch_size', metavar='N',
                   help='Contact batch size (default: 4)')
    p.add_argument('--lr', type=float, help='Base learning rate for both stages (default: 0.0001)')
    p.add_argument('--worker', type=int, metavar='N', help='Contact data loader workers (default: 6, use 0 for the main process)')
    args = p.parse_args()
    if min(args.touch_epochs,args.motion_epochs) <= 0:
        p.error('Epoch counts must be positive')
    if args.touch_batch_size is not None and args.touch_batch_size < 1:
        p.error('--batchsize must be positive')
    if args.worker is not None and args.worker < 0:
        p.error('--worker must be nonnegative')
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        p.error('--lr must be finite and positive')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(key,'2')
    if args.run is None:
        from mix.current_training import train_current
        train_current(args)
        return
    plan, work = build_plan(args.run, args.touch_epochs, args.motion_epochs, args.resume, model_dir=args.model_dir,
                            touch_batch_size=args.touch_batch_size, learning_rate=args.lr, workers=args.worker)
    if args.print_plan:
        print(json.dumps(plan, indent=2))
    else:
        execute(plan,work)

if __name__ == '__main__':
    main()
