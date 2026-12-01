import torch

from mix.motion.pair.continuity import contact_envelope

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.gait_cycle_stability import smooth_array

from mix.motion.gait.toe_heel_integrated import segments

def feasible_lift(hips,knees,ankles,targets,bend):
    upper=(knees-hips).norm(dim=-1);lower=(ankles-knees).norm(dim=-1)
    # Cosine law for the knee's deviation from straight, not its inner angle.
    desired=(upper.square()+lower.square()+2*upper*lower*torch.cos(bend)).clamp_min(.01)
    horizontal=(hips-targets)[...,[0,2]].square().sum(-1)
    height=(desired-horizontal).clamp_min(.01).sqrt()
    delta=targets[...,1]+height-hips[...,1]
    return delta.amin(-1).clamp_min(0)

@torch.no_grad()
def recover(model,motion,data,targets):
    reference=model.last_pre_solver_motion
    _,native=native_from_motion(model,motion,vertices=False)
    world=world_points(native,data)
    _,original=native_from_motion(model,reference,vertices=False)
    original=world_points(original,data)
    active=(data['contact_valid'].reshape(*motion.shape[:2],2)>.5).any(-1)
    gate=contact_envelope(active[...,None],data['frame_valid'],radius=24)[...,0]
    preferred=[]
    for b in range(len(motion)):
        free=(gate[b]<.05)&data['frame_valid'][b].bool()
        if not free.any():preferred.append(motion.new_tensor([30.,30.])*torch.pi/180);continue
        # Early relaxed motion is the reference; exclude the generated release
        # tail that may already contain the crouch under investigation.
        ids=torch.where(free)[0][:15]
        h=original[b,ids][:,[1,2]];k=original[b,ids][:,[4,5]];a=original[b,ids][:,[7,8]]
        u=h-k;v=a-k;cos=(u*v).sum(-1)/(u.norm(dim=-1)*v.norm(dim=-1)).clamp_min(1e-8)
        angle=torch.pi-torch.acos(cos.clamp(-1,1))
        preferred.append(angle.median(0).values.clamp(15*torch.pi/180,40*torch.pi/180))
    bend=torch.stack(preferred)[:,None]
    available=feasible_lift(world[:,:,[1,2]],world[:,:,[4,5]],world[:,:,[7,8]],targets,bend)
    lift=available*(1-gate)
    for b,a,z in segments(data['frame_valid']):lift[b,a:z]=smooth_array(lift[b,a:z],15)
    # Do not raise beyond either leg's reach or alter a fully active frame.
    lift=lift.clamp_min(0).minimum(available)*(1-gate)
    up=data['motion_frame'][...,:3,:3].transpose(-1,-2)[...,1]
    result=motion.clone();result[...,322:325]+=lift[...,None]*up
    return result,dict(preferred_knee_bend_deg=(torch.stack(preferred)*180/torch.pi).tolist(),
        pelvis_lift_max_m_by_actor=lift.amax(1).tolist(),foot_targets_unchanged=True,root_xz_unchanged=True)
