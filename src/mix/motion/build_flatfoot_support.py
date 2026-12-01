import argparse

from collections import defaultdict

import copy

import json

from pathlib import Path

import time

import numpy as np

import torch

from mix.paths import DATA_FOLDER
from mix.motion.flatfoot_support import FootRepair, support_weights, metrics, JOINTS, VERSION

from mix.motion.data import CachedPairs, load_npz, CORE_DATA, DEFAULT

from utils.io import ROOT, atomic_npz, write_json, sha256, now

OUTPUT = ROOT/'output/mix_result/motion/cache_flatfoot_support'

REPORT = ROOT/'output/qualityReport/mix/flatfoot_support'

FIELDS = ('pose', 'native_joints', 'joints', 'gt_sole_height')

def event_stance(events, n):
    """Keep old swing clocks; censored swings must cross window boundaries."""
    out = np.ones((2, n, 2), np.float32)
    for actor in (0, 1):
        p = str(actor)+'_event_target_'
        for i in range(int(events[p+'count'])):
            start, end, side = [int(events[p+k][i]) for k in ('start','end','side')]
            left, right = events[p+'censored'][i]
            a = start if left and start == 0 else start+1
            b = min(n, end+1) if right else min(n, end)
            out[actor, a:b, side] = 0
    return out

def join_sequence(cache, rows):
    n = max(r['ground_window_end'] for _, r in rows)
    seen = np.zeros(n, bool)
    output = {}; stance = np.ones((2, n, 2), np.float32)
    keys = ('pose','betas','trans','motion_frame','frame_valid')
    ground = None
    for index, row in rows:
        pair = cache.base['pairs'][row['index']]
        a, b = row['ground_window_start'], row['ground_window_end']
        if (seen[a:b]).any(): raise ValueError('Unexpected overlapping teacher windows')
        seen[a:b] = True
        for k in keys:
            v = np.stack([p[k].numpy() for p in pair])
            if len(v[0]) != b-a: raise ValueError('Incorrect window offset')
            if k not in output: output[k] = np.zeros((2,n,*v.shape[2:]),v.dtype)
            output[k][:,a:b] = v
        gh = np.stack([p['ground_height'].numpy() for p in pair])
        if ground is not None: np.testing.assert_allclose(ground,gh,atol=1e-6)
        ground = gh
        stance[:,a:b] = event_stance(load_npz(cache.directory/row['event_file']),b-a)
    if not seen.all(): raise ValueError('Missing original sequence frames')
    for k in ('pose','betas','trans'): output[k]=output[k].squeeze(2)
    output['ground_height']=ground
    return output, stance*output['frame_valid'][...,None]

def angle_arrays(markers):
    a = markers[...,:2,:].mean(-2)-markers[...,2,:]
    b = markers[...,0,:]-markers[...,1,:]
    return np.stack([np.degrees(np.arctan2(v[...,1],np.linalg.norm(v[...,[0,2]],axis=-1))) for v in (a,b)],-1)

def repair_sequence(repair, data, stance):
    args = [data[k] for k in ('pose','betas','trans','motion_frame')]
    before = repair.decode(*args, data['ground_height'])
    # Elevated feet in imperfect old event labels are not planted supports.
    eligible = stance*(before['gt_sole_height'] <= .08)
    weight = support_weights(eligible)
    pose = repair.repair(*args, weight)
    after = repair.decode(pose,*args[1:],data['ground_height'])
    # Some recorded legs stand on tilted toes with an already straight knee.
    # A horizontal foot cannot reach the old floor without lowering the whole
    # actor. Do not teach newly floating feet or disturb the hand task: retain
    # those original intervals, with a smooth transition and an explicit flag.
    requested_weight = weight.copy()
    rejected = np.zeros_like(weight, dtype=bool)
    for _ in range(4):
        bad = (weight>0)&(np.abs(after['gt_sole_height']-before['gt_sole_height'])>.01)
        if not bad.any():break
        from scipy.ndimage import maximum_filter1d
        rejected |= maximum_filter1d(bad.astype(np.uint8),size=9,axis=1,mode='nearest').astype(bool)
        weight = support_weights(eligible*(~rejected))
        pose = repair.repair(*args,weight)
        after = repair.decode(pose,*args[1:],data['ground_height'])
    if (np.abs(after['gt_sole_height']-before['gt_sole_height'])[weight>0]>.0101).any():
        raise ValueError('Repair still changes sole height beyond 1cm; review instead of publishing')
    original = data['pose'].reshape(2,-1,52,3)
    revised = pose.reshape(2,-1,52,3)
    unchanged = [j for j in range(52) if j not in JOINTS]
    assert np.array_equal(original[:,:,unchanged],revised[:,:,unchanged])
    for side in (0,1):
        mask = weight[:,:,side] == 0
        for joint in JOINTS[side::2]:
            assert np.array_equal(original[:,:,joint][mask],revised[:,:,joint][mask])
    upper = [0,3,6,9,12,13,14,15,16,17,18,19,20,21,22,23,24]+list(range(25,55))
    upper_error = float(np.abs(after['native_joints'][:,:,upper]-before['native_joints'][:,:,upper]).max())
    assert upper_error < 2e-5
    # No bone stretching, incl. the support-height compensation.
    for a,b in ((1,4),(4,7),(2,5),(5,8)):
        np.testing.assert_allclose(np.linalg.norm(after['native_joints'][:,:,a]-after['native_joints'][:,:,b],axis=-1),
            np.linalg.norm(before['native_joints'][:,:,a]-before['native_joints'][:,:,b],axis=-1),atol=3e-6)
    assert all(np.isfinite(v).all() for v in after.values()) and np.isfinite(pose).all()
    mask = weight >= .999
    old_angles, new_angles = angle_arrays(before['foot_markers']), angle_arrays(after['foot_markers'])
    height_change = after['gt_sole_height']-before['gt_sole_height']
    old_depth, new_depth = np.maximum(-before['gt_sole_height'],0),np.maximum(-after['gt_sole_height'],0)
    report = dict(frames=pose.shape[1], corrected_foot_frames=int((weight>0).sum()), full_flat_foot_frames=int(mask.sum()),
        elevated_support_frames_skipped=int(((stance>.5)&(eligible<.5)).sum()),
        requested_correction_foot_frames=int((requested_weight>0).sum()),
        unreachable_or_transition_frames_retained=int(((requested_weight>0)&(weight==0)).sum()),
        upper_native_max_error_m=upper_error, original_upper_rotations_exact=True, root_trans_and_shape_exact=True,
        before=metrics(before['foot_markers'],before['gt_sole_height'],weight),
        after=metrics(after['foot_markers'],after['gt_sole_height'],weight),
        sole_height_change_cm_quantiles=np.quantile(height_change[weight>0],[0,.5,.95,1]).tolist() if (weight>0).any() else [0]*4,
        new_penetration_increase_max_cm=float(np.maximum(new_depth-old_depth,0).max()*100),
        original_swing_unchanged=True, original_event_clocks_preserved=True)
    report['sole_height_change_cm_quantiles']=[x*100 for x in report['sole_height_change_cm_quantiles']]
    result=dict(pose=pose[:,:,None],**{k:after[k] for k in FIELDS if k!='pose'},
        flatfoot_support_weight=weight, before_angles_deg=old_angles, after_angles_deg=new_angles,
        original_sole_height=before['gt_sole_height'],flatfoot_unreachable=rejected)
    return result,report

def link(path,target):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        from os.path import relpath
        path.symlink_to(relpath(Path(target).resolve(), path.parent.resolve()), target_is_directory=Path(target).is_dir())
    elif path.resolve()!=Path(target).resolve(): raise ValueError('Existing link target mismatch: '+str(path))

def build(output=OUTPUT, report_dir=REPORT):
    torch.set_num_threads(2);output=Path(output).resolve();report_dir=Path(report_dir).resolve()
    output.mkdir(parents=True,exist_ok=True);report_dir.mkdir(parents=True,exist_ok=True)
    identity=dict(version=VERSION,repair_sha256=sha256(Path(__file__).with_name('flatfoot_support.py')),
        builder_sha256=sha256(__file__),source_manifest_sha256=sha256(DEFAULT/'core/manifest.json'),
        smplx_sha256=sha256(DATA_FOLDER/'SMPLX_NEUTRAL.pkl'),ramp_frames=4,max_support_height_m=.08,
        max_new_sole_height_change_m=.01,unreachable_policy='retain original intervals with smooth fade; do not move root/hands')
    marker=output/'build.json'
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))['identity']!=identity:
        raise ValueError('Repair identity changed; choose a fresh output root')
    state=dict(status='building',identity=identity,created=now(),records=[])
    write_json(marker,state)
    repair=FootRepair();meta=copy.deepcopy(json.loads((DEFAULT/'core/manifest.json').read_text(encoding='utf-8')))
    meta.update(status='building',body_overlay_fields=list(FIELDS),body_repair=identity,
        body_overlay_policy='Full sequences before original window slicing; root, upper body, contact labels and event clocks unchanged; repaired foot geometry/height and AMP teachers updated')
    meta['identity']=dict(meta['identity'],body_repair=identity)
    directory=output/'core';directory.mkdir(exist_ok=True)
    write_json(directory/'manifest.json',meta)
    all_angles=[[],[]];all_heights=[];counts={};tick=time.monotonic()
    for split in ('train','calibration'):
        cache=CachedPairs(DEFAULT/'core',split,False);groups=defaultdict(list)
        for i,row in enumerate(cache.rows): groups[row['source_id']].append((i,row))
        counts[split]=dict(sequences=len(groups),windows=len(cache.rows))
        for ordinal,(sid,rows) in enumerate(groups.items()):
            filename=f'body/{split}/{sid}.npz';dest=directory/filename;rp=report_dir/split/(sid+'.json')
            if dest.exists() and rp.exists(): values=load_npz(dest);record=json.loads(rp.read_text(encoding='utf-8'))
            else:
                data,stance=join_sequence(cache,rows);values,record=repair_sequence(repair,data,stance)
                atomic_npz(dest,**values);record.update(source_id=sid,split=split,body_overlay_sha256=sha256(dest));write_json(rp,record)
            assert sha256(dest)==record['body_overlay_sha256']
            for index,row in rows:
                a,b=row['ground_window_start'],row['ground_window_end']
                meta['rows'][split][index].update(body_overlay=filename,body_overlay_start=a,body_overlay_end=b)
                events=load_npz(cache.directory/row['event_file'])
                # Only the geometric lift height changes; clocks/side/count stay.
                for actor in (0,1):
                    p=str(actor)+'_event_target_'
                    for i in range(int(events[p+'count'])):
                        x,z=int(events[p+'start'][i]),int(events[p+'end'][i])
                        side=int(events[p+'side'][i])
                        events[p+'height'][i]=max(0.,float(values['gt_sole_height'][actor,a+x:min(a+z,b),side].max()))
                atomic_npz(directory/row['event_file'],**events)
            mask=values['flatfoot_support_weight']>=.999
            for dest_list,key in zip(all_angles,('before_angles_deg','after_angles_deg')):dest_list.append(values[key][mask])
            all_heights.append((values['gt_sole_height']-values['original_sole_height'])[values['flatfoot_support_weight']>0])
            state['records'].append(record)
            if ordinal%10==0:
                write_json(marker,state);print('FLATFOOT_DATA',split,ordinal+1,len(groups),'seconds',round(time.monotonic()-tick,1),flush=True)
        del cache
    meta.update(status='complete');write_json(directory/'manifest.json',meta)
    # The touch model sees only object inputs; body-only repairs cannot change
    # predictions or the unchanged actor assignment based on hands/root.
    pred=copy.deepcopy(json.loads((DEFAULT/'core/predictions/manifest.json').read_text(encoding='utf-8')))
    pred.update(gt_manifest_sha256=sha256(directory/'manifest.json'),body_only_repair_predictions_reused=True,
        reuse_reason='Object inputs, root/hand trajectories, GT contact points/masks and actor permutation unchanged',
        reused_prediction_manifest_sha256=sha256(DEFAULT/'core/predictions/manifest.json'))
    for split in ('train','calibration'):link(directory/'predictions'/split,DEFAULT/'core/predictions'/split)
    write_json(directory/'predictions/manifest.json',pred)
    link(output/'omomo',DEFAULT/'omomo')
    def summary(values):
        a=np.abs(np.concatenate(values));return dict(frames=len(a),pitch_mean_deg=float(a[:,0].mean()),pitch_p95_deg=float(np.quantile(a[:,0],.95)),
            roll_mean_deg=float(a[:,1].mean()),roll_p95_deg=float(np.quantile(a[:,1],.95)),
            tilt_over5_fraction=float((a.max(-1)>5).mean()),tilt_over12_fraction=float((a.max(-1)>12).mean()))
    heights=np.concatenate(all_heights)
    state.update(status='complete',completed=now(),counts=counts,seconds=time.monotonic()-tick,
        before=summary(all_angles[0]),after=summary(all_angles[1]),
        sole_height_change_cm_quantiles=(np.quantile(heights,[0,.5,.95,.99,1])*100).tolist(),
        max_new_penetration_cm=max(r['new_penetration_increase_max_cm'] for r in state['records']),
        official_test_used_for_training=False,omomo_unchanged=True)
    write_json(marker,state);write_json(report_dir/'summary.json',state)
    print('FLATFOOT_BUILD_COMPLETE',counts,'seconds',round(state['seconds'],1),state['after'],flush=True)
    from mix.motion.audit_data import seal_cache,verify_integrity
    seal_cache(output);verify_integrity(output,full=True)
    print('FLATFOOT_INTEGRITY_VERIFIED',flush=True)
    return state

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT);p.add_argument('--report',type=Path,default=REPORT)
    args=p.parse_args();build(args.output,args.report)
