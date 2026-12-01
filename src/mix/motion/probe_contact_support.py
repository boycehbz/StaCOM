import numpy as np

import torch

from mix.motion.contact_support import (
    VERSION, SETTINGS, load_model, sample, geometry, teacher_stance, update)

from utils.foot_geometry import raw_rotations

from mix.motion.objectives.posture_constraints import pair_depth

from mix.motion.objectives.body_self_collision import scoped_body_self_collision

from utils.rotation_conversions import matrix_to_axis_angle

def stat(value, mask):
    x = value[mask > .5].detach().float()
    return dict(n=len(x), mean=float(x.mean()), p95=float(torch.quantile(x,.95)),
                max=float(x.max())) if len(x) else dict(n=0,mean=None,p95=None,max=None)

@torch.no_grad()
def metrics(model, motion, source, data, actor):
    state = geometry(model,motion,source)
    active = source['contact_valid'].reshape(*motion.shape[:2],2)*source['frame_valid'][...,None]
    target = source['contact_points'].reshape(*motion.shape[:2],2,3)
    distance = (state['palm']-target).norm(dim=-1)
    planned = (model.last_gait_plan['state'].argmax(-1)==0).to(active)*source['frame_valid'][...,None]
    recorded = teacher_stance(data)
    rotation = raw_rotations(motion)[:,:,:22]
    angular = matrix_to_axis_angle(rotation[:,:-1].transpose(-1,-2)@rotation[:,1:]).norm(dim=-1)
    root = state['world'][:,:,0]
    self_depth = scoped_body_self_collision(state['world'])
    partner_depth = pair_depth(state['world']) if actor is None else None
    rows = []
    for person in ([0,1] if actor is None else [actor]):
        valid = source['frame_valid'][person]
        row = dict(actor=person,hands=[],feet=[],
            root_step_cm=stat(torch.diff(root[person],dim=0).norm(dim=-1)*100,valid[1:]*valid[:-1]),
            angular_step_max_deg=stat(angular[person].amax(-1)*180/np.pi,valid[1:]*valid[:-1]),
            self_depth_cm=stat(self_depth[person].flatten(1).amax(-1)*100,valid))
        if partner_depth is not None:
            row['pair_depth_max_cm'] = float(partner_depth.max()*100)
        for h in (0,1):
            mask = active[person,:,h]>.5;d=distance[person,:,h]
            row['hands'].append(dict(hand=h,distance_cm=stat(d*100,mask),
                within10cm=float((d[mask]<=.10).float().mean()) if mask.any() else None))
            sole=state['sole'][person,:,h]
            foot = dict(foot=h,penetration_cm=stat((-sole).clamp_min(0)*100,valid))
            for name,support in [('planned',planned),('recorded',recorded)]:
                mask=support[person,:,h]>.5
                position=state['world'][person,:,[7,8][h]]
                pair=mask[1:]&mask[:-1]
                foot[name]=dict(height_abs_cm=stat(sole.abs()*100,mask),
                    within1cm=float((sole[mask].abs()<=.01).float().mean()) if mask.any() else None,
                    horizontal_slide_cm_frame=stat(torch.diff(position[:,[0,2]],dim=0).norm(dim=-1)*100,pair))
            row['feet'].append(foot)
        rows.append(row)
    return rows

def summarize(records):
    actors=[a for r in records for a in r['actors']]
    def aggregate(rows,key):
        rows=[r[key] for r in rows if r[key]['n']]
        n=sum(r['n'] for r in rows)
        return dict(n=n,mean=sum(r['mean']*r['n'] for r in rows)/n if n else None,
                    worst_mean=max((r['mean'] for r in rows),default=None),
                    max=max((r['max'] for r in rows),default=None))
    hands=[h for a in actors for h in a['hands']]
    feet=[f for a in actors for f in a['feet']]
    result=dict(contact_cm=aggregate(hands,'distance_cm'),
        root_step_cm=aggregate(actors,'root_step_cm'),angular_step_max_deg=aggregate(actors,'angular_step_max_deg'),
        penetration_cm=aggregate(feet,'penetration_cm'),self_depth_cm=aggregate(actors,'self_depth_cm'))
    n=sum(h['distance_cm']['n'] for h in hands)
    result['contact_within10cm']=sum(h['within10cm']*h['distance_cm']['n'] for h in hands if h['within10cm'] is not None)/max(n,1)
    for name in ('planned','recorded'):
        rows=[f[name] for f in feet]
        result[name+'_support_height_abs_cm']=aggregate(rows,'height_abs_cm')
        result[name+'_support_slide_cm_frame']=aggregate(rows,'horizontal_slide_cm_frame')
        n=sum(r['height_abs_cm']['n'] for r in rows)
        result[name+'_support_within1cm']=sum(r['within1cm']*r['height_abs_cm']['n'] for r in rows if r['within1cm'] is not None)/max(n,1)
    return result

def evaluation_items(calibration, core_count, omomo_count):
    result=[]
    for source,count in [('core4d',core_count),('omomo',omomo_count)]:
        cache=calibration[source]
        choices=[];seen=set()
        for i,row in enumerate(cache['rows']):
            if row['source_id'] in seen:
                continue
            pair=cache['pairs'][i]
            if len(pair[0]['frame_valid'])<32 or not any(p['conditioning_contact_valid'].sum()>0 for p in pair):
                continue
            seen.add(row['source_id']);choices.append(i)
        ids=np.linspace(0,len(choices)-1,min(count,len(choices))).round().astype(int)
        for i in ids:
            index=choices[i]
            for actor in ([None] if source=='core4d' else [0,1]):
                result.append(dict(dataset=source,index=index,actor=actor,source_id=cache['rows'][index]['source_id']))
    return result
