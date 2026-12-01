import argparse

import json

from pathlib import Path

import numpy as np

import torch

import trimesh

from scipy.spatial import cKDTree

from mix.demo.outputs import RELEASE_CONTACT
from utils.io import ROOT, DATA, MOTION, sha256, write_json, atomic_npz

from model.contact import load_checkpoint

from mix.touch.predict import infer

from mix.touch.conditioning import build_fixed_condition

def person_assignment(points, valid, truth, labels):
    """One left/right-preserving permutation for the complete sequence."""
    scores = []
    for swap in (False, True):
        p = points[:, ::-1] if swap else points
        v = valid[:, ::-1] if swap else valid
        error = np.linalg.norm(p-truth, axis=-1)
        scores.append(float((error*labels).sum()/max(labels.sum(), 1))
                      + .05*float(np.abs(v-labels).mean()))
    return bool(scores[1] < scores[0]), scores

@torch.no_grad()
def prepare(checkpoint, cache=MOTION/'cache', data_root=DATA, device='cuda:0', smoke=False):
    torch.set_num_threads(2)
    checkpoint, cache, data_root = Path(checkpoint), Path(cache), Path(data_root)
    model, saved = load_checkpoint(checkpoint, device)
    if saved['config'].get('dry_run') and not smoke:
        raise ValueError('Smoke contact predictions require --smoke and a temporary cache')
    if smoke and ROOT/'output/temper' not in cache.resolve().parents:
        raise ValueError('Smoke prediction caches belong under output/temper')
    identity = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=sha256(checkpoint),
        epoch=saved['epoch'], data_manifest_sha256=sha256(data_root/'conversion_manifest.json'),
        motion_manifest_sha256=sha256(cache/'manifest.json'))
    output = cache/'predicted_contacts'
    marker = output/'manifest.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError('Predicted cache identity mismatch')
        if old['status'] == 'complete':
            return
    write_json(marker, dict(status='preparing', **identity))
    metadata = json.loads((cache/'manifest.json').read_text())
    records = {}
    for split, rows in metadata['windows'].items():
        if smoke and split == 'evaluation':
            continue
        groups = {}
        for row in rows:
            groups.setdefault(row['source_id'], []).append(row)
        for ordinal, (source_id, group) in enumerate(groups.items()):
            with np.load(data_root/'sequences'/(source_id+'.npz')) as z:
                trajectory = z['obj_pose'].copy()
                truth, labels = z['contact_points'].copy(), z['contact_valid'].copy()
            mesh = trimesh.load(group[0]['mesh'], force='mesh', process=False)
            condition = build_fixed_condition(mesh, trajectory, seed=42)
            result = infer(model, condition, device)
            points, valid = result['points_unmasked'], result['valid']
            swapped, scores = person_assignment(points, valid, truth, labels)
            if swapped:
                points, valid = points[:, ::-1].copy(), valid[:, ::-1].copy()
            local = np.einsum('tji,tphj->tphi', trajectory[:, :3, :3], points-trajectory[:, None, None, :3, 3])
            nearest = cKDTree(mesh.vertices).query(local.reshape(-1, 3))[1]
            normals = np.asarray(mesh.vertex_normals)[nearest].reshape(*local.shape).astype(np.float32)
            normals = np.einsum('tij,tphj->tphi', trajectory[:, :3, :3], normals)
            for row in group:
                start, end = row['source_start'], row['source_end']
                n = end-start
                origin = trajectory[start, :3, 3].copy()
                origin[1] = 0
                p = np.zeros((2, 120, 1, 2, 3), np.float32)
                v = np.zeros((2, 120, 1, 2), np.float32)
                normal = np.zeros_like(p)
                p[:, :n, 0] = np.moveaxis(points[start:end]-origin, 1, 0)
                v[:, :n, 0] = np.moveaxis(valid[start:end], 1, 0)
                normal[:, :n, 0] = np.moveaxis(normals[start:end], 1, 0)
                atomic_npz(output/split/(Path(row['file']).stem+'.npz'),
                    conditioning_contact_points=p*v[..., None], conditioning_contact_valid=v,
                    conditioning_contact_normals=normal*v[..., None])
            records[source_id] = dict(split=split, swapped=swapped, assignment_scores=scores)
            if ordinal % 20 == 0 or ordinal+1 == len(groups):
                print(json.dumps(dict(event='predicted_contacts', split=split, sequences=ordinal+1, total=len(groups))), flush=True)
    write_json(marker, dict(status='complete', **identity, contact_source='Pred',
        assignment='one permutation per original sequence; labels used only to map supervision IDs',
        full_sequence_fixed_points=True, records=records))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=RELEASE_CONTACT)
    p.add_argument('--cache', type=Path, default=MOTION/'cache')
    p.add_argument('--data-root', type=Path, default=DATA)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    prepare(a.checkpoint, a.cache, a.data_root, a.device, a.smoke)
