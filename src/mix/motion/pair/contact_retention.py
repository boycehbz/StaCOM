import torch

import torch.nn.functional as F

from utils.rotation_conversions import matrix_to_axis_angle, axis_angle_to_matrix, matrix_to_rotation_6d

from mix.motion.gait.plan_gt_teacher import between,two_bone

from utils.body import native_from_motion

from mix.motion.pair.temporal_contact import _filter

@torch.no_grad()
def arm_proposal(model,motion,data):
    """Maintain the generated elbow plane and exact FK bone lengths.

    Only shoulder/elbow/wrist local rotations change. Wrist world rotation
    is initially preserved; the existing solver performs surface fitting.
    The proposal is admitted using the full solver safety/temporal guard.
    """
    rot=model.rotations(motion);v,n=native_from_motion(model,motion)
    palm=model.sparse_hands.palms(v[:,:,model.sparse_hands.ids])
    target=data['contact_points'].squeeze(2)
    normals=F.normalize(data['contact_normals'].squeeze(2),dim=-1)
    active=data['contact_valid'].squeeze(2)*data['frame_valid'][...,None]
    parents=model.smpl.model.parents[:22].tolist();glob=[]
    for i in range(22):glob.append(rot[:,:,i] if i==0 else glob[parents[i]]@rot[:,:,i])
    result=rot.clone()
    for side in (0,1):
        shoulder,elbow,wrist=16+side,18+side,20+side
        goal=target[:,:,side]+.003*normals[:,:,side]-(palm[:,:,side]-n[:,:,wrist])
        ne,nw,_=two_bone(n[:,:,shoulder],n[:,:,elbow],n[:,:,wrist],goal)
        gs=between(n[:,:,elbow]-n[:,:,shoulder],ne-n[:,:,shoulder])@glob[shoulder]
        ge=between(n[:,:,wrist]-n[:,:,elbow],nw-ne)@glob[elbow]
        result[:,:,shoulder]=glob[parents[shoulder]].transpose(-1,-2)@gs
        result[:,:,elbow]=gs.transpose(-1,-2)@ge
        result[:,:,wrist]=ge.transpose(-1,-2)@glob[wrist]
        ids=[shoulder,elbow,wrist]
        delta=matrix_to_axis_angle(result[:,:,ids]@rot[:,:,ids].transpose(-1,-2))
        # Use the principal SO(3) logarithm before bounded temporal filtering.
        angle=delta.norm(dim=-1,keepdim=True)
        delta=torch.where(angle>torch.pi,delta*(1-2*torch.pi/angle.clamp_min(1e-8)),delta)
        delta=model.limit_vectors(delta,torch.deg2rad(delta.new_tensor(100.)))
        delta=delta*active[:,:,side,None,None]
        delta=_filter(delta,data['frame_valid'],2.,6)
        result[:,:,ids]=axis_angle_to_matrix(delta)@rot[:,:,ids]
    output=motion.clone();output[...,:312]=matrix_to_rotation_6d(result).flatten(-2)
    return output
