import torch

import torch.nn.functional as F

import numpy as np

from scipy.interpolate import CubicSpline

from mix.motion.pair.coordination import arm_lengths

from utils.body import native_from_motion

from mix.motion.gait.gait_cycle_stability import pre_refine

from mix.motion.gait.gait_cycle_stability import smooth_array

from utils.rotation_conversions import matrix_to_rotation_6d

from mix.motion.objectives.feasibility import pair_depth

from utils.distance import collision_values

@torch.no_grad()
def prepare(model, motion, data):
    # Smooth rotations before solving global translation. Unlike local IK,
    # translation moves the pelvis, feet and shoulders together.
    stable = pre_refine(model, motion, data)
    rotation=model.rotations(stable)
    # The inherited stabilizer only covers joints 0..12. Stabilize neck,
    # shoulders and arms as well; hand/finger contact is repaired downstream.
    for b in range(len(stable)):
        length=int(data['frame_valid'][b].sum())
        target=smooth_array(rotation[b,:length,13:22],9,endpoint=True)
        u,_,vh=torch.linalg.svd(target);sign=torch.linalg.det(u@vh)
        diag=torch.ones_like(sign)[...,None].expand(*sign.shape,3).clone();diag[...,-1]=sign
        rotation[b,:length,13:22]=(u*diag[...,None,:])@vh
    stable[...,:312]=matrix_to_rotation_6d(rotation).flatten(-2)
    vertices, native = native_from_motion(model, stable)
    body_vertices=vertices[:,:,model.object_penetration_vertices].detach()
    valid = data['frame_valid']
    active = data['contact_valid'].squeeze(2) * valid[..., None]
    target = data['contact_points'].squeeze(2).detach()
    shoulders = native[:, :, [16, 17]].detach()
    reach = (arm_lengths(native) - .025).clamp_min(.1)
    pair = valid[:, 1:] * valid[:, :-1]
    triple = pair[:, 1:] * valid[:, :-2]
    # Whole-trajectory optimization: endpoints are not pinned to failed roots.
    # No per-frame accept/reject masks are ever applied to the emitted motion.
    with torch.enable_grad():
        knots=max(4,int(np.ceil(native.shape[1]/12))+1)
        clock=np.arange(native.shape[1]);anchors=np.linspace(0,native.shape[1]-1,knots)
        basis=torch.as_tensor(CubicSpline(anchors,np.eye(knots),axis=0,bc_type='natural')(clock),device=native.device,dtype=native.dtype)
        controls=torch.zeros(len(native),knots,2,device=native.device,dtype=native.dtype,requires_grad=True)
        optimizer = torch.optim.Adam([controls], lr=.025)
        for iteration in range(360):
            offset=torch.einsum('tk,bkd->btd',basis,controls)
            shift = torch.stack((offset[..., 0], torch.zeros_like(offset[..., 0]), offset[..., 1]), -1)
            excess = F.relu((shoulders + shift[:, :, None] - target).norm(dim=-1) - reach)
            contact = ((excess / .05).square() * active).sum() / active.sum().clamp_min(1)
            velocity = torch.diff(offset, dim=1)
            acceleration = torch.diff(offset, n=2, dim=1)
            continuity = (velocity.square().sum(-1) * pair).sum() / pair.sum().clamp_min(1)
            smooth = (acceleration.square().sum(-1) * triple).sum() / triple.sum().clamp_min(1)
            # Solve the two paths jointly: independently reaching the same
            # box can otherwise pull hips/legs through the partner.
            pair_cost,pair_overlap=pair_depth(native.detach()+shift[:,:,None])
            object_depth,_=collision_values(body_vertices+shift[:,:,None],data)
            collision=(object_depth/.03).square().amax(-1)
            loss = (contact + .04 * offset.square().mean() + 3. * continuity + 1200. * smooth
                    +100.*pair_cost.mean()+100.*pair_cost.amax()
                    +30.*collision.mean()+30.*collision.amax())
            if iteration==240:optimizer.param_groups[0]['lr']=.005
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            with torch.no_grad():
                controls.mul_((1.5 / controls.norm(dim=-1, keepdim=True).clamp_min(1.5)))
        offset=torch.einsum('tk,bkd->btd',basis,controls).detach()
    shift = torch.stack((offset[..., 0], torch.zeros_like(offset[..., 0]), offset[..., 1]), -1).detach()
    stable[..., 322:325] += shift
    # Root-anchored sparse landings share the same corrected world root.
    # Retain the original event timing; additional step learning is separate.
    rotation = data['motion_frame'][..., :3, :3]
    world_shift = (rotation @ shift[..., None]).squeeze(-1)
    original = model.last_motion_plan['position'].detach().clone()
    model.last_motion_plan = dict(model.last_motion_plan)
    model.last_motion_plan['position'] = original + world_shift
    model.last_root_follow_metrics = dict(
        enabled=True, learned=False, uses_human_gt=False,
        maximum_root_shift_m=shift.norm(dim=-1).amax(1).tolist(),
        original_plan_position=original, corrected_plan_position=model.last_motion_plan['position'].detach().clone(),
        iterations=360, control_radius_m=1.5, cubic_knots=knots, event_timing_unchanged=True)
    return stable
