import hashlib,json,os,uuid

from pathlib import Path

import numpy as np

SHAPES=dict(torso=(96,3),root=(3,),shoulder=(2,3),target=(2,3),
 torso_lower=(),torso_upper=(),torso_valid=(),arm_lower=(2,),arm_upper=(2,),arm_valid=(2,),
 gt_clearance=(),gt_shoulder_distance=(2,))

def read_targets(data):
    if 'spacing_cache_hit' not in data or not bool(data['spacing_cache_hit'].all()):return None
    return {k:data['spacing_cached_'+k] for k in SHAPES}

def save_targets(targets,data):
    if 'spacing_cache_file' not in data:return
    arrays=None
    for b,name in enumerate(data['spacing_cache_file']):
        path=Path(name)
        if path.exists():continue
        if arrays is None:arrays={k:v.detach().cpu().numpy() for k,v in targets.items()}
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.stem+'.'+uuid.uuid4().hex+'.tmp.npz')
        try:
            np.savez(temp,**{k:v[b] for k,v in arrays.items()})
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
