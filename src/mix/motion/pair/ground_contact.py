import torch

import torch.nn.functional as F

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.plan_gt_teacher import between, two_bone

from utils.foot_geometry import raw_rotations

from utils.rotation_conversions import matrix_to_rotation_6d

VERSION = 'double_mesh_sole_absolute_v10'

def sole_heights(model, motion, data):
    vertices, native = native_from_motion(model, motion)
    ground = torch.as_tensor(data.get('ground_height', model.ground_height), device=motion.device, dtype=motion.dtype)
    if ground.ndim == 1: ground = ground[:, None]
    heights = torch.stack([world_points(vertices[:, :, ids], data)[..., 1].amin(-1)
        for ids in (model.left_foot_vertices, model.right_foot_vertices)], -1)
    return heights - ground[..., None], native

def upper_envelope(value, valid, radius=3):
    """Smooth nonnegative majorant, separately inside valid segments."""
    result = torch.zeros_like(value)
    for b in range(len(value)):
        edges = torch.diff(F.pad(valid[b].bool().to(torch.int), (1, 1)))
        for start, end in zip(torch.where(edges == 1)[0], torch.where(edges == -1)[0]):
            start, end = int(start), int(end)
            x = value[b, start:end].T[None]
            high = F.max_pool1d(F.pad(x, (radius * 2, radius * 2), mode='replicate'), radius * 4 + 1, stride=1)
            smooth = F.avg_pool1d(F.pad(high, (radius, radius), mode='replicate'), radius * 2 + 1, stride=1)
            result[b, start:end] = smooth[0].T
    return result

def summarize(sole, valid):
    rows = []
    for b in range(len(sole)):
        for side in (0, 1):
            h = sole[b, :, side][valid[b] > .5]
            depth = (-h).clamp_min(0)
            rows.append(dict(actor=b, foot=('left', 'right')[side], frames=len(h),
                minimum_height_m=float(h.min()) if len(h) else None,
                penetration_max_m=float(depth.max()) if len(h) else 0.,
                penetration_mean_m=float(depth.mean()) if len(h) else 0.,
                below_1mm_rate=float((h < -.001).float().mean()) if len(h) else 0.))
    return rows

@torch.no_grad()
def repair(model, motion, data, iterations=12, clearance=.002, strict=True):
    valid=data['frame_valid']; result=motion.clone()
    initial,_=sole_heights(model,result,data)
    parents=model.smpl.model.parents[:22].tolist()
    used=0
    for used in range(iterations):
        sole,native=sole_heights(model,result,data)
        deficit=(clearance-sole).clamp_min(0)*valid[...,None]
        if float(deficit.max()) <= .0001: break
        lift=upper_envelope(deficit,valid).clamp_max(.04)
        rot=raw_rotations(result); glob=[]
        for j in range(22): glob.append(rot[:,:,j] if j==0 else glob[parents[j]]@rot[:,:,j])
        proposed=rot.clone()
        # World up expressed in the model's fixed motion frame.
        up=data['motion_frame'][...,:3,:3].transpose(-1,-2)[...,1]
        for side in (0,1):
            hip,knee,ankle=1+side,4+side,7+side
            goal=native[:,:,ankle]+lift[:,:,side,None]*up
            nk,na,_=two_bone(native[:,:,hip],native[:,:,knee],native[:,:,ankle],goal)
            gh=between(native[:,:,knee]-native[:,:,hip],nk-native[:,:,hip])@glob[hip]
            gk=between(native[:,:,ankle]-native[:,:,knee],na-nk)@glob[knee]
            proposed[:,:,hip]=glob[parents[hip]].transpose(-1,-2)@gh
            proposed[:,:,knee]=gh.transpose(-1,-2)@gk
            proposed[:,:,ankle]=gk.transpose(-1,-2)@glob[ankle]
        candidate=result.clone()
        for joint in (1,2,4,5,7,8):
            candidate[...,joint*6:(joint+1)*6]=matrix_to_rotation_6d(proposed[:,:,joint])
        candidate=model.constrain_motion(candidate)
        result=torch.where(valid[...,None]>.5,candidate,result)
    final,_=sole_heights(model,result,data)
    rows=summarize(final,valid)
    passed=all(r['penetration_max_m']<=.0005 for r in rows)
    report=dict(version=VERSION,passed=passed,iterations=used+1,clearance_m=clearance,
        before=summarize(initial,valid),after=rows,root_translation_changed=False,object_changed=False)
    if strict and not passed: raise RuntimeError('Absolute foot clearance failed: '+str(report))
    return result,report

def penetration_loss(sole, valid):
    """No cancellation across feet/people; penalize the worst foot too."""
    depth=F.relu(-sole)*valid[...,None]
    squared=(depth/.01).square()
    by_foot=squared.sum(1)/valid.sum(1).clamp_min(1)[:,None]
    peak=squared.amax(1)
    return by_foot.mean()+by_foot.max()+.1*peak.mean()

def losses(model, motion, data):
    # Dense sampling, checkpointed by the caller when training long sequences.
    from torch.utils.checkpoint import checkpoint
    fixed=torch.cat((motion[...,:312],motion[...,312:322].detach(),motion[...,322:]),-1)
    sole=checkpoint(lambda value:sole_heights(model,value,data)[0],fixed,use_reentrant=False)
    target=data['gt_sole_height'].detach().clamp_min(0)
    valid=data['frame_valid']
    # Height supervision includes both stance and swing; clearing the floor
    # by lifting every foot must not be an alternative optimum.
    error=F.smooth_l1_loss(sole/.02,target/.02,beta=1.,reduction='none')
    per_foot=(error*valid[...,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None]
    return {'v10_absolute_floor_loss':penetration_loss(sole,valid),
        'v10_sole_tracking_loss':per_foot.mean()+per_foot.max()}
