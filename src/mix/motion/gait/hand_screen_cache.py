import hashlib,json,os,uuid

from pathlib import Path

import numpy as np

import torch

MASKS=('hand_label_valid','wrist_label_valid','grasp_valid')

def read_hand_screen(data):
    if 'hand_screen_cache_hit' not in data or not bool(data['hand_screen_cache_hit'].all()):return False
    for k in MASKS:data[k]=data['hand_screen_cached_'+k]
    data['hand_fit_pseudo_counts']=data['hand_screen_cached_counts'].sum(0)
    data['_hand_fit_screened']=True
    return True

def save_hand_screen(data,original_grasp):
    if 'hand_screen_cache_file' not in data:return
    arrays={k:data[k].detach().cpu().numpy() for k in MASKS}
    counts=torch.stack((original_grasp.sum((1,2)),data['grasp_valid'].sum((1,2))),-1).detach().cpu().numpy()
    for b,name in enumerate(data['hand_screen_cache_file']):
        path=Path(name)
        if path.exists():continue
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.stem+'.'+uuid.uuid4().hex+'.tmp.npz')
        try:
            np.savez(tmp,counts=counts[b],**{k:v[b] for k,v in arrays.items()});os.replace(tmp,path)
        finally:tmp.unlink(missing_ok=True)
