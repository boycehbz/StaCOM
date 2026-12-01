import torch

from mix.motion.support_pose import axes,features,penalties,support_weights

from utils.foot_geometry import raw_rotations

EXTRA=('v51_support_pose_loss',)

def training_losses(model,state,data):
    valid=data['frame_valid']
    with torch.no_grad():
        stance=(data['v2_teacher_stance']>.5)&(valid[...,None]>0)
        rotation=data['motion_frame'][...,:3,:3]@raw_rotations(model._encode_motion(data))[:,:,0]
        right,forward=axes(rotation)
        weights=support_weights(stance,valid)
    value=penalties(features(state,right,forward,stance),stance,valid,weights)
    return {EXTRA[0]:value}
