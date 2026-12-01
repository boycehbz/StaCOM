"""Shared OMOMO source identity and group split, without loading test poses."""
from mix.paths import DATA_FOLDER, ROOT, rebase, training_cache
import hashlib
import json
from pathlib import Path
import numpy as np

OMOMO = DATA_FOLDER / 'smplx/omomo_smplx_corrected_120'
SINGLE_CACHE = DATA_FOLDER / 'motion/omomo/windows'
CONTACT_CACHE = DATA_FOLDER / 'smplx/cache_corrected_5cm'
INDEX = training_cache('motion') / 'omomo_source_index.json'


def omomo_group_split(seq_names, seed=20261110):
    groups = sorted(set(seq_names))
    order = np.random.default_rng(seed).permutation(len(groups))
    calibration = {groups[i] for i in order[:max(1, int(round(.1 * len(groups))))]}
    return {name: 'calibration' if name in calibration else 'train' for name in groups}


def ensure_omomo_index(path=INDEX):
    """All windows of one recording remain in one split; official test excluded."""
    from utils.io import sha256, write_json
    path = Path(path)
    annotation = OMOMO / 'annot/train.pkl'
    identity = dict(annotation_sha256=sha256(annotation), split_seed=20261110,
                    calibration_fraction=.1, source_fps=30., model_fps=15., stride=2)
    if path.exists():
        value = rebase(json.loads(path.read_text()))
        if value['identity'] != identity:
            raise ValueError('OMOMO index source changed')
        return value
    import joblib
    data = joblib.load(annotation)
    assignments = omomo_group_split(x['meta']['seq_name'] for x in data)
    rows = []
    for i, sequence in enumerate(data):
        m = sequence['meta']
        rows.append(dict(index=i, source_id='omomo:' + m['seq_name'],
            seq_name=m['seq_name'], split=assignments[m['seq_name']],
            mesh=str((OMOMO/m['obj_path']).resolve()), obj_path=m['obj_path'],
            source_start=int(m['source_start']), source_end=int(m['source_end']),
            source_length=int(m['source_length']), frames=len(sequence['frames']),
            window_file=str(SINGLE_CACHE/'train'/f'{i:05d}.npz'),
            contact_file=str(CONTACT_CACHE/'train/contacts_5cm'/f'{Path(m["obj_path"]).stem}_seq{i:05d}.npz')))
    value = dict(identity=identity, rows=rows, groups=assignments,
        official_test_used=False, status='complete',
        source_cache_semantics='fixed horizontal world origin; recorded body with accepted pseudo wrists/fingers')
    write_json(path, value)
    return value
