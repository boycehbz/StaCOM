import json

from pathlib import Path

import torch

from mix.paths import SOURCE_ROOT
from utils.io import sha256,write_json

from mix.motion.pair_dataset import collate_pairs

from mix.motion.pair.ground_contact import VERSION,repair,sole_heights

from mix.motion.pair.sparse_labels import representable_pairs

from utils.rotation_conversions import matrix_to_axis_angle

def build(model,source,directory,contact_sha,split):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    identity=dict(version=VERSION,source=str(Path(source).resolve()),source_sha256=sha256(source),
        contact_sha256=contact_sha,repair_code_sha256=sha256(SOURCE_ROOT/'mix/motion/pair/ground_contact.py'),
        cache_code_sha256=sha256(Path(__file__)),foot_limits=[model.foot_pose_center.tolist(),model.foot_pose_radius.tolist()],
        max_frames=120,split=split,labels_cm=10)
    path=directory/(split+'.pt');meta=directory/(split+'.json')
    if path.exists():
        previous=json.loads(meta.read_text())
        if previous['identity']!=identity or previous['sha256']!=sha256(path):raise ValueError('Stale grounded cache')
        print('V10_CACHE_HIT',split,flush=True);return torch.load(path,map_location='cpu',weights_only=False)
    cached=torch.load(source,map_location='cpu',weights_only=False)
    if cached['contact_sha256']!=contact_sha:raise ValueError('Pred contact cache mismatch')
    pairs=[];rows=[];reports=[]
    with torch.no_grad():
        for index,(pair,row) in enumerate(zip(cached['pairs'],cached['rows'])):
            data=collate_pairs([pair]);data={k:v.cuda() if torch.is_tensor(v) else v for k,v in data.items()}
            motion=model._encode_motion(data)
            motion,report=repair(model,motion,data,strict=True)
            vertices,aux,native=model._decode_smpl(motion,return_native=True)
            pose=matrix_to_axis_angle(model.rotations(motion)).flatten(-2).cpu()
            sole=sole_heights(model,motion,data)[0].cpu()
            updated=[]
            for actor in (0,1):
                d=dict(pair[actor]);d.update(pose=pose[actor,:,None],native_joints=native[actor].cpu(),
                    joints=aux[actor].cpu(),gt_sole_height=sole[actor])
                updated.append(d)
            for start,end,part in representable_pairs(updated,max_frames=120):
                pairs.append(part)
                rows.append(dict(row,ground_window_start=start+row.get('planner_start',0),
                    ground_window_end=end+row.get('planner_start',0)))
            reports.append(dict(source_id=row['source_id'],**report))
            if index%10==0:print('V10_CACHE_BUILD',split,index+1,len(cached['pairs']),flush=True)
    out=dict(pairs=pairs,rows=rows,contact_sha256=contact_sha,identity=identity)
    temp=path.with_suffix('.tmp.pt');torch.save(out,temp);temp.replace(path)
    write_json(meta,dict(identity=identity,sha256=sha256(path),pairs=len(pairs),
        sources=len({r['source_id'] for r in rows}),reports=reports))
    return out
