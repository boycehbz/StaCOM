"""Compact, provenance-checked targets and deterministic balanced source sampling."""
import hashlib
import inspect
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import trimesh
from torch.utils.data import Dataset, Sampler

from utils.storage import ROOT, SLOTS, sha256
from mix.touch.conditioning import build_fixed_condition
from preprocessing.omomo.compute_contacts import cache_name

CORE_ROOT = ROOT/'data/smplx/core4d/contacts_10cm'
OMOMO_ROOT = ROOT/'data/smplx/omomo_smplx_corrected_120'
OMOMO_CONTACT = ROOT/'data/smplx/cache_corrected_5cm/train/contacts_5cm'
CACHE_VERSION = 'mix_touch_10cm_physical15_compact_v1'


def tree_digest(directory, pattern):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob(pattern)):
        digest.update(str(path.relative_to(directory)).encode())
        digest.update(sha256(path).encode())
    return digest.hexdigest()


def source_identity(sources):
    payload = dict(version=CACHE_VERSION, **sources)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_sources(core_root, omomo_root, omomo_contacts, seed, limit):
    """Fingerprint actual annotations, labels, meshes, and target semantics."""
    semantics = '\n'.join(inspect.getsource(f) for f in
                          (fixed_targets, _geometry, omomo_group_split, build_fixed_condition))
    return dict(core_manifest=sha256(core_root/'conversion_manifest.json'),
        core_cache_manifest=sha256(core_root/'contacts/cache_manifest.json'),
        core_mesh_content_sha256=tree_digest(core_root/'mesh','*.obj'),
        core_contact_content={split:tree_digest(core_root/'contacts'/split/'contacts_5cm','*.npz')
                              for split in ('train','calibration')},
        omomo_annotation=sha256(omomo_root/'annot/train.pkl'),
        omomo_contacts=str(omomo_contacts.resolve()),
        omomo_contact_content_sha256=tree_digest(omomo_contacts,'*.npz'),
        omomo_mesh_content_sha256=tree_digest(omomo_root/'mesh','*.obj'),
        builder_semantics_sha256=hashlib.sha256(semantics.encode()).hexdigest(),
        target_version=CACHE_VERSION,seed=seed,limit=limit)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def omomo_group_split(seq_names, seed=20261110):
    """Official training groups only; a window can never cross this split."""
    groups = np.asarray(sorted(set(seq_names)))
    order = np.random.default_rng(seed).permutation(len(groups))
    ncal = max(1, int(round(len(groups)*.1)))
    calibration = set(groups[order[:ncal]].tolist())
    return {'train': sorted(set(groups.tolist())-calibration), 'calibration': sorted(calibration)}


def fixed_targets(pose, points, labels):
    """Cache exactly the mode/neighborhood and lower median used by v5 losses."""
    local = np.einsum('tji,tphj->tphi', pose[:, :3, :3], points-pose[:, None, None, :3, 3])
    people = points.shape[1]
    target = np.zeros((people, 2, 3), np.float32)
    active = labels.any(0).astype(np.float32)
    for actor in range(people):
        for hand in range(2):
            q = local[labels[:, actor, hand]>.5, actor, hand]
            if len(q):
                near = np.linalg.norm(q[:, None]-q[None], axis=-1)<.05
                target[actor, hand] = q[near[near.sum(1).argmax()]].mean(0)
    pair_target = np.zeros((people*2, people*2, 3), np.float32)
    pair_valid = np.zeros((people*2, people*2), np.float32)
    flat, keep = local.reshape(len(pose), people*2, 3), labels.reshape(len(pose), people*2)>.5
    for i in range(people*2):
        for j in range(i+1, people*2):
            both = keep[:, i]&keep[:, j]
            if both.any():
                delta = flat[both, i]-flat[both, j]
                median = np.partition(delta, (len(delta)-1)//2, axis=0)[(len(delta)-1)//2]
                pair_target[i, j], pair_target[j, i] = median, -median
                pair_valid[i, j] = pair_valid[j, i] = 1
    return target, active, pair_target, pair_valid


def _geometry(root, relative, geometry):
    key = str((root/relative).resolve())
    if key not in geometry:
        mesh = trimesh.load(key, force='mesh', process=False)
        state = np.random.get_state()
        try:
            cond = build_fixed_condition(mesh, np.eye(4, dtype=np.float32)[None], seed=42)
        finally:
            np.random.set_state(state)
        geometry[key] = dict(local=torch.from_numpy(cond['obj_points'][0]),
                             bps=torch.from_numpy(cond['obj_bps'][0]), sha256=sha256(key))
    return key


def prepare_cache(cache_root, core_root=CORE_ROOT, omomo_root=OMOMO_ROOT,
                  omomo_contacts=OMOMO_CONTACT, seed=20261110, limit=None):
    """Only static data are cached; trainable model features are never detached."""
    cache_root, core_root, omomo_root, omomo_contacts = map(Path, (cache_root, core_root, omomo_root, omomo_contacts))
    cache_root.mkdir(parents=True, exist_ok=True)
    core_manifest = json.loads((core_root/'conversion_manifest.json').read_text())
    if core_manifest.get('threshold_m') != .1 or core_manifest.get('slot_order') != SLOTS:
        raise ValueError('Expected repaired Core4D 10cm four-hand source')
    sources = cache_sources(core_root,omomo_root,omomo_contacts,seed,limit)
    identity = source_identity(sources)
    cache_file = cache_root/('compact_smoke.pt' if limit else 'compact.pt')
    manifest_file = cache_root/('manifest_smoke.json' if limit else 'manifest.json')
    if cache_file.exists() and manifest_file.exists():
        old = json.loads(manifest_file.read_text())
        from mix.paths import rebase
        recorded = old['sources']
        if (old.get('identity') != source_identity(recorded) or rebase(recorded) != sources
                or old.get('cache_sha256') != sha256(cache_file)):
            raise RuntimeError('Contact cache provenance changed; choose a new cache directory')
        return cache_file
    records, geometry = [], {}
    for split in ('train', 'calibration'):
        sequences = joblib.load(core_root/f'annot/{split}.pkl')
        if sha256(core_root/f'annot/{split}.pkl') != core_manifest['annotation_sha256'][split]:
            raise ValueError('Core annotation provenance mismatch')
        chosen = np.linspace(0, len(sequences)-1, min(limit, len(sequences)), dtype=int) if limit else range(len(sequences))
        for index in chosen:
            row = sequences[index]; meta = row['meta']
            path = core_root/'contacts'/split/'contacts_5cm'/cache_name(int(index), row)
            with np.load(path, allow_pickle=False) as z:
                points, valid = z['points'].copy(), z['valid'].copy()
                if z['slot_order'].tolist() != SLOTS:
                    raise ValueError('Core contact slot order mismatch')
            pose = np.stack([frame['obj_pose'] for frame in row['frames']]).astype(np.float32)
            geometry_key = _geometry(core_root, meta['obj_path'], geometry)
            fixed, active, pairs, pair_valid = fixed_targets(pose, points, valid)
            records.append(dict(source=0, source_index=int(index), split=split, sequence=meta['seq_name'],
                object=meta['obj_name'], geometry=geometry_key, obj_pose=torch.from_numpy(pose),
                contact_points=torch.from_numpy(points), contact_valid=torch.from_numpy(valid),
                fixed_target=torch.from_numpy(fixed), fixed_valid=torch.from_numpy(active),
                pair_target=torch.from_numpy(pairs), pair_valid=torch.from_numpy(pair_valid)))
        print(json.dumps(dict(event='cache_core', split=split, windows=len(chosen))), flush=True)
        del sequences
    sequences = joblib.load(omomo_root/'annot/train.pkl')
    groups = omomo_group_split([row['meta']['seq_name'] for row in sequences], seed)
    calibration = set(groups['calibration'])
    meta_index = []
    picked = {'train': 0, 'calibration': 0}
    for index, row in enumerate(sequences):
        meta = row['meta']; split = 'calibration' if meta['seq_name'] in calibration else 'train'
        meta_index.append(dict(index=index, sequence=meta['seq_name'], split=split, length=len(row['frames']), **{
            k: meta[k] for k in ('obj_path', 'source_start', 'source_end')}))
        if limit and picked[split] >= limit:
            continue
        path = omomo_contacts/f"{Path(meta['obj_path']).stem}_seq{index:05d}.npz"
        with np.load(path, allow_pickle=False) as z:
            if len(z['points']) != len(row['frames']):
                raise ValueError(f'OMOMO contact/window mismatch: {path}')
            points = z['points'][::2, :1].astype(np.float32)
            distances = z['distances'][::2, :1]
            if not np.isfinite(distances).all() or (distances < 0).any():
                raise ValueError(f'Invalid continuous OMOMO contact distances: {path}')
            valid = (distances <= .10).astype(np.float32)
        pose = np.stack([frame['obj_pose'] for frame in row['frames'][::2]]).astype(np.float32)
        geometry_key = _geometry(omomo_root, meta['obj_path'], geometry)
        fixed, active, pairs, pair_valid = fixed_targets(pose, points, valid)
        records.append(dict(source=1, source_index=index, split=split, sequence=meta['seq_name'],
            object=Path(meta['obj_path']).stem.split('_s')[0], geometry=geometry_key,
            obj_pose=torch.from_numpy(pose), contact_points=torch.from_numpy(points),
            contact_valid=torch.from_numpy(valid), fixed_target=torch.from_numpy(fixed),
            fixed_valid=torch.from_numpy(active), pair_target=torch.from_numpy(pairs),
            pair_valid=torch.from_numpy(pair_valid)))
        picked[split] += 1
        if (index+1)%1000 == 0:
            print(json.dumps(dict(event='cache_omomo', done=index+1, total=len(sequences))), flush=True)
    write_json(cache_root/'omomo_split.json', dict(seed=seed, groups=groups, annotation_sha256=sources['omomo_annotation']))
    write_json(cache_root/'omomo_index.json', meta_index)
    del sequences
    # Object/hand balance is computed only on observed training actors.
    counts = {}
    for row in records:
        if row['split'] != 'train': continue
        key = f"{row['source']}:{row['object']}"
        valid = row['contact_valid']
        entry = counts.setdefault(key, torch.zeros(2, 2))
        entry[:, 0] += valid.sum((0, 1)); entry[:, 1] += (1-valid).sum((0, 1))
    totals = sum(counts.values()); fallback = float(1.1*totals[:, 1].sum()/totals[:, 0].sum().clamp_min(1))
    balance = {key: torch.where((value>0).all(-1), 1.1*value[:, 1]/value[:, 0].clamp_min(1),
                  torch.full((2,), fallback)) for key, value in counts.items()}
    tmp = cache_file.with_suffix('.tmp')
    torch.save(dict(records=records, geometry=geometry, balance=balance, fallback=fallback), tmp); tmp.replace(cache_file)
    sizes = {f'{source}/{split}': sum(r['source']==source and r['split']==split for r in records)
             for source in (0,1) for split in ('train','calibration')}
    write_json(manifest_file, dict(version=CACHE_VERSION, identity=identity, sources=sources, windows=sizes,
        fps=15, core_stride=1, omomo_stride=2, threshold_m=.10, cache_sha256=sha256(cache_file),
        omomo_split_sha256=sha256(cache_root/'omomo_split.json'),
        core_test_used=False, omomo_test_used=False, learnable_features_cached=False))
    return cache_file


class MixedContactDataset(Dataset):
    def __init__(self, cache_file, split='train', source=None):
        saved = torch.load(cache_file, map_location='cpu', weights_only=False)
        self.rows = [r for r in saved['records'] if r['split']==split and (source is None or r['source']==source)]
        self.geometry, self.balance, self.fallback = saved['geometry'], saved['balance'], saved['fallback']
        self.source_indices = {s: [i for i, r in enumerate(self.rows) if r['source']==s] for s in (0,1)}

    def __len__(self): return len(self.rows)

    def __getitem__(self, token):
        index, actor = token if isinstance(token, tuple) else (token, 0)
        row = self.rows[index]; geom = self.geometry[row['geometry']]; length = len(row['obj_pose'])
        if length > 120 or not length: raise ValueError('Unexpected contact window length')
        pose = torch.eye(4).repeat(120, 1, 1); pose[:length] = row['obj_pose']
        points = torch.zeros(120, 1024, 6)
        points[:length, :, :3] = torch.einsum('tij,nj->tni', pose[:length,:3,:3], geom['local'][:,:3])+pose[:length,None,:3,3]
        points[:length, :, 3:] = torch.einsum('tij,nj->tni', pose[:length,:3,:3], geom['local'][:,3:])
        target, valid = torch.zeros(120,2,2,3), torch.zeros(120,2,2)
        fixed, active = torch.zeros(2,2,3), torch.zeros(2,2)
        pair_target, pair_valid = torch.zeros(4,4,3), torch.zeros(4,4)
        if row['source']==0:
            target[:length], valid[:length] = row['contact_points'], row['contact_valid']
            fixed[:], active[:] = row['fixed_target'], row['fixed_valid']
            pair_target[:], pair_valid[:] = row['pair_target'], row['pair_valid']
            actor_mask = torch.ones(2)
        else:
            target[:length,actor], valid[:length,actor] = row['contact_points'][:,0], row['contact_valid'][:,0]
            fixed[actor], active[actor] = row['fixed_target'][0], row['fixed_valid'][0]
            pair_target[actor*2:actor*2+2,actor*2:actor*2+2] = row['pair_target']
            pair_valid[actor*2:actor*2+2,actor*2:actor*2+2] = row['pair_valid']
            actor_mask = torch.nn.functional.one_hot(torch.tensor(actor),2).float()
        frames = torch.zeros(120); frames[:length] = 1
        weights = self.balance.get(f"{row['source']}:{row['object']}", torch.full((2,),self.fallback))
        return dict(obj_pose=pose,obj_points=points,obj_bps=geom['bps'][None].expand(120,-1)*frames[:,None],
            contact_points=target,contact_valid=valid,frame_valid=frames,actor_mask=actor_mask,
            fixed_target=fixed,fixed_valid=active,pair_target=pair_target,pair_valid=pair_valid,
            local_points=geom['local'][:,:3],valid_pos_weight=weights[None].expand(2,-1),
            source=torch.tensor(row['source']), source_index=torch.tensor(row['source_index']))


class BalancedSourceSampler(Sampler):
    """One complete Core epoch + equally many OMOMO windows, without starvation.

    Every OMOMO cycle visits every window once, then flips its supervised slot.
    This is resumable from the epoch index without saving mutable RNG state.
    """
    def __init__(self, dataset, seed=20261110):
        self.dataset, self.seed, self.epoch = dataset, seed, 0
        self.core = list(dataset.source_indices[0])
        self.omomo = np.random.default_rng(seed).permutation(dataset.source_indices[1]).tolist()
        if not self.core or not self.omomo: raise ValueError('Mixed training requires both data sources')
    def set_epoch(self, epoch): self.epoch = epoch
    def __len__(self): return 2*len(self.core)
    def __iter__(self):
        tokens = [(i,0) for i in self.core]
        for ordinal in range(self.epoch*len(self.core), (self.epoch+1)*len(self.core)):
            index = self.omomo[ordinal%len(self.omomo)]
            tokens.append((index,(index+ordinal//len(self.omomo))%2))
        order = np.random.default_rng(self.seed+self.epoch).permutation(len(tokens))
        return iter([tokens[i] for i in order])
