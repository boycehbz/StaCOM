"""Export an official OMOMO test recording for MIX contact and motion inference."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import torch

from mix.paths import ROOT, omomo_raw_folder
from preprocessing.omomo.convert_smplx import convert_sequence
from utils.smpl_torch_batch import SMPLXModel
from utils.storage import sha256, write_json


@torch.no_grad()
def export(source, name, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work) / 'sequence'
        _write_recording(source, name, staging)
        staging.rename(output)


def _write_recording(source, name, output):
    test = source / 'test_diffusion_manip_seq_joints24.p'
    rows = joblib.load(test)
    items = rows.items() if isinstance(rows, dict) else enumerate(rows)
    matches = [(key, row) for key, row in items if row['seq_name'] == name]
    if len(matches) != 1:
        raise ValueError(f'Expected one official test recording named {name}, found {len(matches)}')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'mesh').mkdir()
    model = SMPLXModel(device='cpu', model_path=str(ROOT / 'data/SMPLX_NEUTRAL.pkl')).eval()
    index, raw = matches[0]
    seq, reason = convert_sequence(raw, index, source, output / 'mesh', 4, {}, model, 'cpu')
    if seq is None:
        raise ValueError(f'{name}: {reason}')
    frames = seq['frames'][::2]
    trajectory = np.stack([f['obj_pose'] for f in frames])
    poses, betas, translations = [
        torch.from_numpy(np.stack([f['person1'][key] for f in frames]))
        for key in ('pose', 'betas', 'trans')]
    low = []
    for i in range(0, len(frames), 32):
        vertices, _ = model(betas[i:i+32], poses[i:i+32], translations[i:i+32])
        low.extend(vertices[:, :, 1].amin(1).tolist())
    np.save(output / 'trajectory.npy', trajectory, allow_pickle=False)
    mesh = seq['meta']['obj_path']
    write_json(output / 'manifest.json', dict(
        source_collection='OMOMO', source_split='test', source_sequence=name,
        source_index=int(index), source_sha256=sha256(test), source_fps=30, physical_hz=15,
        mesh=mesh, mesh_sha256=sha256(output / mesh), trajectory='trajectory.npy',
        trajectory_sha256=sha256(output / 'trajectory.npy'), ground_height_m=float(np.quantile(low, .05)),
        ground_estimate='5th percentile of recorded SMPL-X body minimum height'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=omomo_raw_folder())
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory for this recording')
    args = parser.parse_args()
    export(args.source, args.sequence, args.output)
