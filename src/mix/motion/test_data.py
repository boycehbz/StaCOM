"""Integration checks for source identity, physical time and label coordinates."""
import argparse
from pathlib import Path
import numpy as np
import torch
from mix.motion.data import load_cache, load_npz
from mix.motion.data_sources import ensure_omomo_index


def check(root):
    index=ensure_omomo_index()
    groups={s:{r['source_id'] for r in index['rows'] if r['split']==s} for s in ('train','calibration')}
    assert not groups['train']&groups['calibration']
    results=[]
    for kind in ('core','omomo'):
        for split in ('train','calibration'):
            cache,_=load_cache(Path(root)/kind,split,require_prediction=False)
            for i in range(min(2,len(cache['pairs']))):
                pair=cache['pairs'][i];row=cache['rows'][i]
                assert all(torch.isfinite(v).all() for p in pair for v in p.values() if torch.is_tensor(v))
                for p in pair:
                    assert p['training_body_collision_grid'].shape==(2,128,128,128)
                    assert p['collision_grid'].shape==(2,64,64,64)
                    torch.testing.assert_close(p['root_pelvis_world'],p['native_joints'][:,0]+p['motion_frame'][:,:3,3],atol=2e-5,rtol=0)
                    n=int(p['event_target_count']);a=p['event_target_start'][:n];peak=p['event_target_peak'][:n];z=p['event_target_end'][:n]
                    assert ((a<peak)&(peak<z)&(z<=len(p['frame_valid']))).all()
                if kind=='core':
                    original=cache['pairs'].base['pairs'][row['index']]
                    teacher=cache['pairs'].core_body_pair(i)
                    for actor in range(2):
                        for key in ('pose','trans','joints','native_joints','contact_points','contact_valid'):
                            expected=teacher[actor][key] if key in cache['manifest'].get('body_overlay_fields',[]) else original[actor][key]
                            assert torch.equal(pair[actor][key],expected),key
                else:
                    raw=load_npz(row['window_file']);ids=np.arange(0,int(raw['frame_valid'].sum()),2)
                    assert np.array_equal(pair[0]['pose'].numpy(),raw['pose'][ids])
                    assert np.array_equal(pair[0]['obj_pose'].numpy(),raw['obj_pose'][ids])
                    raw_contact=load_npz(row['contact_file'])
                    assert np.array_equal(pair[0]['contact_valid'].numpy(),(raw_contact['distances'][ids]<=.10).astype(np.float32))
                    active=pair[0]['contact_valid'].numpy()>.5
                    world=pair[0]['contact_points'].numpy()+pair[0]['motion_frame'][:,:3,3].numpy()[:,None,None]
                    np.testing.assert_allclose(world[active],raw_contact['points'][ids][active],atol=1e-6)
                    assert np.array_equal(np.asarray(row['source_frame_indices']),ids+row['source_start'])
                results.append(dict(dataset=kind,split=split,index=i,frames=len(pair[0]['frame_valid']),passed=True))
    return dict(checks=results,group_split_disjoint=True,core_body_overlay_applied=bool(load_cache(Path(root)/'core','train',False)[0]['manifest'].get('body_overlay_fields')),
        omomo_exact_stride2=True,source_physical_seconds_preserved=True,contact_threshold_cm=10)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,required=True);parser.add_argument('--output',type=Path)
    args=parser.parse_args();result=check(args.cache)
    if args.output:
        from utils.io import write_json
        write_json(args.output,result)
    print(result)
