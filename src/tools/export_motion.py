"""Export the motion network and its fixed sampling parameters in a single file."""
import argparse
import hashlib
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mix.demo.runtime import read_motion_checkpoint
from mix.paths import rebase
from utils.storage import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    digest = sha256(args.checkpoint)
    saved, contact, epoch = read_motion_checkpoint(args.checkpoint, digest)
    cfg = saved['model_config']
    arm = saved.get('arm_prior')
    if arm is None:
        arm = Path(rebase(cfg['natural_arm_prior_path'])).read_bytes()
    if hashlib.sha256(arm).hexdigest() != cfg['natural_arm_prior_sha256']:
        parser.error('Arm prior differs from the one used by the motion checkpoint')
    release = {k: saved[k] for k in ('model_state_dict', 'model_config', 'gait_template_bank', 'global_step')}
    release.update(format='stacom_motion_inference', contact={'sha256': contact},
                   display_epoch=epoch, source_sha256=digest, arm_prior=arm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent) as tmp:
        torch.save(release, tmp)
        tmp.flush()
        os.link(tmp.name, args.output)
    print(sha256(args.output), args.output)


if __name__ == '__main__':
    main()
