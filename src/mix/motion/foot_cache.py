from collections.abc import Sequence

from pathlib import Path

import hashlib

import numpy as np

import torch

import trimesh

from mix.motion.audit_volume import object_samples

from utils.io import ROOT, atomic_npz, sha256

CACHE = ROOT/'output/mix_result/motion/cache/foot_geometry'

VERSION = 'v54_surface4096_seed53_exact_vertex_bottom'

class FootPairs(Sequence):
    def __init__(self, pairs, cache_root=CACHE):
        self.wrapped = pairs
        self.cache_root = Path(cache_root)
        self.objects = {}
        self.bottoms = {}

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def __len__(self):
        return len(self.wrapped)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        pair = [dict(p) for p in self.wrapped[index]]
        path = str(self.rows[index]['mesh'])
        if path not in self.objects:
            key = hashlib.sha256((VERSION+sha256(Path(path))).encode()).hexdigest()
            target = self.cache_root/(key+'.npz')
            if not target.exists():
                mesh = trimesh.load(path, force='mesh', process=False)
                atomic_npz(target, cloud=object_samples(mesh,4096).astype(np.float32),
                           vertices=np.asarray(mesh.vertices,dtype=np.float32))
            with np.load(target) as saved:
                self.objects[path] = (torch.from_numpy(saved['cloud'].copy()), saved['vertices'].copy())
        cloud, vertices = self.objects[path]
        if index not in self.bottoms:
            pose = pair[0]['obj_pose'].numpy()
            bottom = (np.einsum('ti,vi->tv',pose[:,1,:3],vertices)+pose[:,None,1,3]).min(-1)
            self.bottoms[index] = torch.from_numpy(bottom.astype(np.float32))
        for p in pair:
            p['foot_object_cloud_v54'] = cloud
            p['object_bottom_v54'] = self.bottoms[index]
        return pair

def prepare_cache(cache, source, split):
    return dict(cache, pairs=FootPairs(cache['pairs']),
                geometry_overlay=dict(version=VERSION, cache=str(CACHE), source=source, split=split,
                                      changes_recorded_floor=False, changes_motion_targets=False))
