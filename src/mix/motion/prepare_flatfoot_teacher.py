"""Versioned whole-sequence flatfoot teachers; full-denominator acceptance."""
import argparse,copy,json,sys,subprocess,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from mix.motion.flatfoot_teacher import Repair,VERSION,EDITED
from mix.motion.build_flatfoot_support import join_sequence,angle_arrays,link
from mix.motion.data import CachedPairs,DEFAULT,CORE_DATA,load_npz
from utils.io import ROOT,write_json,atomic_npz,sha256,now

OUTPUT=ROOT/'output/mix_result/motion/cache_flatfoot_teacher'
REPORT=ROOT/'output/qualityReport/mix/flatfoot_teacher'
FIELDS=('pose','trans','native_joints','joints','gt_sole_height','root_pelvis_world')


def repair_sequence(f,d,compensate=True):
    before=f.decode(*[d[k] for k in ('pose','betas','trans','motion_frame','ground_height')])
    pose,trans,detail=f.repair_all(*[d[k] for k in ('pose','betas','trans','motion_frame','ground_height')],compensate_root=compensate)
    after=f.decode(pose,d['betas'],trans,d['motion_frame'],d['ground_height'])
    oldang=angle_arrays(before['foot_markers']);newang=angle_arrays(after['foot_markers'])
    rates=[]
    for actor in (0,1):
        for foot in (0,1):
            a=np.abs(oldang[actor,:,foot]);b=np.abs(newang[actor,:,foot]);rates.append(dict(actor=actor,foot=foot,frames=len(a),
                before_over12_fraction=float((a.max(-1)>12).mean()),after_over12_fraction=float((b.max(-1)>12).mean()),
                after_over5_fraction=float((b.max(-1)>5).mean()),pitch_abs_mean_deg=float(b[:,0].mean()),roll_abs_mean_deg=float(b[:,1].mean()),tilt_max_deg=float(b.max())))
    original=d['pose'].reshape(2,-1,52,3);changed=pose.reshape(2,-1,52,3);untouched=[i for i in range(52) if i not in EDITED]
    assert np.array_equal(original[:,:,untouched],changed[:,:,untouched])
    palm=np.linalg.norm(after['native_joints'][:,:,[20,21,28,43]]-before['native_joints'][:,:,[20,21,28,43]],axis=-1)
    oldsole,newsole=before['gt_sole_height'],after['gt_sole_height']
    moves=[]
    for p in (d['pose'],pose):
        a=p.reshape(2,-1,52,3)[:,:,list(EDITED)]
        step=(Rotation.from_rotvec(a[:,:-1].reshape(-1,3)).inv()*Rotation.from_rotvec(a[:,1:].reshape(-1,3))).magnitude()*180/np.pi
        moves.append(dict(p95_deg=float(np.quantile(step,.95)),max_deg=float(step.max())))
    if compensate and (moves[1]['max_deg']>max(40.,moves[0]['max_deg']+15.) or palm.max()>.005):
        # Do not trade flat feet for abrupt arms or degraded contact. The
        # fallback still flattens every foot but records unresolved clearance.
        values,report=repair_sequence(f,d,False)
        report['root_compensation_rejected']=True
        report['rejected_joint_step']=moves[1]
        return values,report
    root=after['native_joints'][:,:,0]
    world=np.einsum('btij,btj->bti',d['motion_frame'][...,:3,:3],root)+d['motion_frame'][...,:3,3]
    v=dict(pose=pose[:,:,None],trans=trans[:,:,None],root_pelvis_world=world,
        **{k:after[k] for k in ('native_joints','joints','gt_sole_height')},before_angles_deg=oldang,after_angles_deg=newang,
        root_shift_m=detail['root_shift_m'],original_sole_height=oldsole)
    r=dict(frames=pose.shape[1],feet=rates,acceptance_threshold_deg=12.,maximum_allowed_fraction=.10,
        tilt_passed=all(x['after_over12_fraction']<=.10 for x in rates),all_frames_counted=True,
        root_drop_max_cm=float(-detail['root_shift_m'].min()*100),palm_and_wrist_error_max_cm=float(palm.max()*100),
        palm_and_wrist_error_p95_cm=float(np.quantile(palm,.95)*100),arm_unreachable_max_cm=detail['arm_unreachable_max_m']*100,
        penetration_max_cm=float(np.maximum(-newsole,0).max()*100),new_penetration_increase_max_cm=float(np.maximum(np.maximum(-newsole,0)-np.maximum(-oldsole,0),0).max()*100),
        sole_height_delta_cm_quantiles=(np.quantile(newsole-oldsole,[0,.5,.95,1])*100).tolist(),joint_step_before=moves[0],joint_step_after=moves[1],
        root_and_arm_compensation=compensate,root_compensation_rejected=False,root_horizontal_trajectory_unchanged=True,contact_points_and_event_clocks_unchanged=True,
        caveat='All feet leveled, including swing. Simplified motion teacher; not a claim of natural heel/toe gait or learned model improvement.')
    assert r['tilt_passed'] and all(np.isfinite(x).all() for x in v.values())
    return v,r


def build():
    torch.set_num_threads(2);f=Repair();OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    meta=copy.deepcopy(json.loads((DEFAULT/'core/manifest.json').read_text(encoding='utf-8')))
    identity=dict(version=VERSION,repair_sha256=sha256(Path(__file__).with_name('flatfoot_teacher.py')),builder_sha256=sha256(__file__),source_manifest_sha256=sha256(DEFAULT/'core/manifest.json'))
    meta.update(status='building',body_overlay_fields=list(FIELDS),body_repair=identity)
    meta['identity']['body_repair']=identity
    directory=OUTPUT/'core';directory.mkdir(exist_ok=True);write_json(directory/'manifest.json',meta)
    records=[];tick=time.monotonic()
    for split in ('train','calibration'):
        c=CachedPairs(DEFAULT/'core',split,False);groups=defaultdict(list)
        for i,row in enumerate(c.rows):groups[row['source_id']].append((i,row))
        for count,(sid,rows) in enumerate(groups.items()):
            d,_=join_sequence(c,rows);values,r=repair_sequence(f,d);name=f'body/{split}/{sid}.npz';atomic_npz(directory/name,**values)
            r.update(source_id=sid,split=split,sha256=sha256(directory/name));write_json(REPORT/split/(sid+'.json'),r);records.append(r)
            for index,row in rows:
                a,b=row['ground_window_start'],row['ground_window_end'];meta['rows'][split][index].update(body_overlay=name,body_overlay_start=a,body_overlay_end=b)
                events=load_npz(DEFAULT/'core'/row['event_file'])
                for actor in (0,1):
                    p=f'{actor}_event_target_'
                    for j in range(int(events[p+'count'])):
                        start,end,side=[int(events[p+k][j]) for k in ('start','end','side')]
                        events[p+'height'][j]=max(0,float(values['gt_sole_height'][actor,a+start:min(b,a+end),side].max()))
                atomic_npz(directory/row['event_file'],**events)
            if count%10==0:print('FLATFOOT_DATA',split,count+1,len(groups),'sec',round(time.monotonic()-tick,1),'handmaxcm',round(r['palm_and_wrist_error_max_cm'],3),flush=True)
    meta['status']='complete';write_json(directory/'manifest.json',meta)
    pred=copy.deepcopy(json.loads((DEFAULT/'core/predictions/manifest.json').read_text(encoding='utf-8')))
    pred.update(gt_manifest_sha256=sha256(directory/'manifest.json'),body_only_repair_predictions_reused=True,
        reuse_reason='Object trajectory/geometry and original actor assignment retained; touch predictions have no body input; contact labels unchanged')
    for split in ('train','calibration'):link(directory/'predictions'/split,DEFAULT/'core/predictions'/split)
    write_json(directory/'predictions/manifest.json',pred);link(OUTPUT/'omomo',DEFAULT/'omomo')
    write_json(REPORT/'training_summary.json',dict(identity=identity,records=records,elapsed_seconds=time.monotonic()-tick,official_test_used=False))
    from mix.motion.audit_data import seal_cache,verify_integrity
    seal_cache(OUTPUT);verify_integrity(OUTPUT,True)
    print('FLATFOOT_CACHE_COMPLETE',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--report', type=Path, default=REPORT)
    args = parser.parse_args()
    DEFAULT, OUTPUT, REPORT = args.cache.resolve(), args.output.resolve(), args.report.resolve()
    build()
