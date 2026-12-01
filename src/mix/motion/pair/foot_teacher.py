import torch

from utils.foot_geometry import raw_rotations

from mix.motion.gait.plan_aligned_flow import leg_channels

from mix.motion.gait.plan_gt_teacher import local_points

from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights

@torch.no_grad()
def constrain_teacher(model,aligned,teacher,data):
    result=dict(teacher)
    motion=model.constrain_motion(teacher['teacher_motion'])
    vertices,aux,native=model._decode_smpl(motion,return_native=True)
    motion=motion.clone();motion[...,325:]=aux.flatten(-2)
    rotation=raw_rotations(motion)
    sole=foot_heights(vertex_heights(vertices,ground_plane(data,model.ground_height)),
                      model.left_foot_vertices,model.right_foot_vertices)
    result.update(teacher_motion=motion,rotations=rotation,
                  points=local_points(native,rotation[:,:,0]),sole=sole,
                  geometric_reliability_mask=teacher['mask']*(teacher['reach_error']<.015)*
                    ((sole-teacher['desired_sole']).abs()<.003))
    mask=leg_channels(motion)
    return aligned*(1-mask)+motion*mask,result
