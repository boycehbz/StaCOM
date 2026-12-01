import math

import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import reduce_channels, robust

from mix.motion.pair.support import windows, targets

from mix.motion.objectives.feasibility import foot_tilt, leg_limit

from utils.foot_geometry import coordinates, principal_log, JOINTS

def support_tracking(world, root, rotation, table, valid):
    masks = windows(table, valid)
    goal, _ = targets(world, root, rotation, table, valid)
    ankles = world[:, :, [7, 8]]
    event = ankles.gather(2, table['side'][:, None, :, None].expand(-1, world.shape[1], -1, 3))
    initial = ankles[:, :1].detach()
    errors = torch.cat(((ankles-initial)[..., [0, 2]].norm(dim=-1),
                        (event-goal[:, None])[..., [0, 2]].norm(dim=-1)), -1)
    mask = torch.cat((masks['initial'], masks['event']), -1)
    lock = reduce_channels(robust(errors/.05), mask)
    # An interval's mask must persist at both frames: never punish swing or
    # a genuine landing transition as sliding. Includes terminal support.
    positions = torch.cat((ankles, event), 2)[..., [0, 2]]
    speed = (positions[:, 1:]-positions[:, :-1]).norm(dim=-1)
    slide = reduce_channels(robust(speed/.01), mask[:, 1:]*mask[:, :-1]) if world.shape[1]>1 else world.sum()*0
    return lock, slide

def losses(model, motion, data, world, truth, r, g, sole):
    valid = data['frame_valid']
    gait, plan = model.last_gait_plan, model.last_motion_plan
    stance = (gait['state'].detach().argmax(-1)==0).to(valid)*valid[..., None]
    gt_stance = data['gt_sole_height'].detach() <= .04
    phase = ((stance>.5)==gt_stance).to(valid)*valid[..., None]
    out = {}
    lock, slide = support_tracking(world, plan['position'], plan['rotation'], gait['book_table'], valid)
    out['raw35_stance_anchor_loss'] = 2*lock
    out['raw35_stance_slide_loss'] = slide
    # Detach the desired height so a bad generated foot cannot erase a step.
    out['raw35_sole_plan_loss'] = reduce_channels(robust((sole-gait['height_target'].detach())/.04), valid)
    out['raw35_sole_teacher_loss'] = reduce_channels(robust((sole-data['gt_sole_height'].detach().clamp_min(0))/.04), phase)
    a, b = r[:, :, list(JOINTS)], g[:, :, list(JOINTS)]
    side = [0, 1, 0, 1]
    teacher_ok = coordinates(g, model.foot_pose_center, model.foot_pose_radius).norm(dim=-1)<=1.00001
    foot_mask = phase[:, :, side]*teacher_ok
    chord = (a-b).square().sum((-1,-2))/(8*math.sin(math.radians(10)/2)**2)
    out['raw35_foot_pose_loss'] = model.foot_pose_weights['pose']*reduce_channels(chord, foot_mask)
    pair = valid[:,1:]*valid[:,:-1]
    if motion.shape[1]>1:
        da, db = a[:,:-1].transpose(-1,-2)@a[:,1:], b[:,:-1].transpose(-1,-2)@b[:,1:]
        coherent = principal_log(db).norm(dim=-1)<math.radians(15)
        error = (da-db).square().sum((-1,-2))/(8*math.sin(math.radians(5)/2)**2)
        out['raw35_foot_velocity_loss'] = model.foot_pose_weights['velocity']*reduce_channels(error, foot_mask[:,1:]*foot_mask[:,:-1]*coherent)
    else: out['raw35_foot_velocity_loss'] = motion.sum()*0
    out['raw35_leg_local_loss'] = model.double_v5_weights['leg_local']*reduce_channels((r[:,:,[1,2,4,5]]-g[:,:,[1,2,4,5]]).square().sum((-1,-2))/8, phase[:,:,side])
    out['raw35_leg_limit_loss'] = model.double_v5_weights['leg_limit']*reduce_channels(leg_limit(r,model.double_v5_limits),valid)
    sine,_ = foot_tilt(world); gsine,_ = foot_tilt(truth)
    limit = math.sin(math.radians(model.double_v5_settings['stance_tilt_deg']))**2
    out['raw35_stance_orientation_loss'] = model.double_v5_weights['stance_orientation']*reduce_channels(F.relu(sine-torch.maximum(gsine.detach(),sine.new_tensor(limit))).square(),stance)
    # Local spine/neck motion can follow the recorded natural bend while the
    # new horizontal root stays free to avoid objects. No arm endpoint teacher.
    ids = [3,6,9,12,15]
    out['raw35_torso_pose_loss'] = 10*reduce_channels((r[:,:,ids]-g[:,:,ids]).square().sum((-1,-2))/8,valid)
    torso = r[:,:,3]@r[:,:,6]@r[:,:,9]; gt = g[:,:,3]@g[:,:,6]@g[:,:,9]
    out['raw35_bend_coordination_loss'] = 3*reduce_channels((torso-gt).square().sum((-1,-2))/8,valid)
    from model.amp_features import angular_velocity
    dv = angular_velocity(r[:,:,ids],model.motion_fps)-angular_velocity(g[:,:,ids],model.motion_fps)
    out['raw35_torso_velocity_loss'] = .05*reduce_channels(F.smooth_l1_loss(dv[:,1:],torch.zeros_like(dv[:,1:]),beta=.5,reduction='none').mean(-1),pair) if motion.shape[1]>1 else motion.sum()*0
    accel = torch.diff(dv[:,1:],dim=1)*model.motion_fps
    out['raw35_torso_acceleration_loss'] = .001*reduce_channels(F.smooth_l1_loss(accel,torch.zeros_like(accel),beta=2.,reduction='none').mean(-1),pair[:,1:]*valid[:,:-2]) if motion.shape[1]>2 else motion.sum()*0
    return out
