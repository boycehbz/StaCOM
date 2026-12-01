import numpy as np

import torch

from utils.rotation_conversions import matrix_to_axis_angle,axis_angle_to_matrix,matrix_to_rotation_6d

from utils.foot_geometry import raw_rotations

from mix.motion.pair.continuity import contact_envelope,blend_rotation

from mix.motion.gait.toe_heel_integrated import segments

from mix.motion.gait.trajectory_step_plan import yaw_axes

def root_path(value,fps=30.):
    """Robust global path fit with acceleration/endpoint velocity regularity.

    A single solve spans approach, contact and release; no per-state root
    replacement or zero-padding. Linear interior motion is retained.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    n=len(value)
    if n<3:return value.clone()
    x=value.detach().cpu().double().numpy();d1=diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csc')
    d2=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
    y=x.copy();weight=np.ones(n)
    for _ in range(10):
        speed=np.linalg.norm(d1@y,axis=-1)*fps
        speed_weight=100*np.maximum(speed/1.5-1,0)
        speed_weight[:2]+=80;speed_weight[-2:]+=80
        penalty=250*(d2.T@d2)+d1.T@diags(speed_weight)@d1
        y=spsolve(diags(weight,format='csc')+penalty,weight[:,None]*x)
        weight=np.minimum(1.,.06/np.maximum(np.linalg.norm(y-x,axis=-1),1e-8))
    return torch.as_tensor(y,device=value.device,dtype=value.dtype)

def limited_log(r,limit):
    v=matrix_to_axis_angle(r);norm=v.norm(dim=-1,keepdim=True)
    v=torch.where(norm>torch.pi,v*(1-2*torch.pi/norm.clamp_min(1e-8)),v)
    return v*(limit[...,None]/v.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)

@torch.no_grad()
def coordinate(motion,data,model=None):
    """Coordinate pelvis/spine/head as chains; arms keep their natural motion.

    Only excessively bent chains are shortened. Spine rotation is shared by
    all three links to prevent a lumbar hinge with counter-rotating neck.
    Contact admission ramps anticipate pickup and recover after release.
    """
    r=raw_rotations(motion);result=motion.clone();frame=data['motion_frame'][...,:3,:3]
    active=(data['contact_valid'].reshape(*motion.shape[:2],2)>.5).any(-1,keepdim=True)
    gate=contact_envelope(active,data['frame_valid'],radius=24)[...,0]
    # Pelvis: preserve heading, limit excessive lean as a whole rotation.
    world=frame@r[:,:,0];yaw=yaw_axes(world)
    lean=limited_log(yaw.transpose(-1,-2)@world,(12+38*gate)*torch.pi/180)
    pelvis=yaw@axis_angle_to_matrix(lean)
    result[...,:6]=matrix_to_rotation_6d(frame.transpose(-1,-2)@pelvis)
    # Keep the cumulative spine direction, distribute its bend instead of
    # allowing a 60-degree lumbar kink and opposing upper-spine rotation.
    combined=r[:,:,3]@r[:,:,6]@r[:,:,9]
    bend=limited_log(combined,(18+57*gate)*torch.pi/180)
    for j,share in ((3,.35),(6,.35),(9,.30)):
        result[...,j*6:(j+1)*6]=matrix_to_rotation_6d(axis_angle_to_matrix(bend*share))
    head=r[:,:,12]@r[:,:,15]
    neck=limited_log(head,(20+15*gate)*torch.pi/180)
    for j,share in ((12,.4),(15,.6)):
        result[...,j*6:(j+1)*6]=matrix_to_rotation_6d(axis_angle_to_matrix(neck*share))
    if model is not None:
        # A coordinated spine changes the shoulder position even at the same
        # root. Compensate that kinematic change before replanning support;
        # do not buy reach by bending the lower back again or pulling to dots.
        from utils.body import native_from_motion
        from mix.motion.gait.gait_cycle_stability import smooth_array
        original=native_from_motion(model,motion,vertices=False)[1][:,:,[16,17]].mean(2)
        corrected=native_from_motion(model,result,vertices=False)[1][:,:,[16,17]].mean(2)
        delta=(original-corrected)*gate[...,None]
        for b,a,z in segments(data['frame_valid']):delta[b,a:z]=smooth_array(delta[b,a:z],15)
        result[...,322:325]+=delta
    return result

def reach_plan(model,motion,data):
    """Minimum continuous root correction for BOTH hands before foot planning.

    The old final solver could move shoulders 20cm by twisting the spine.
    Resolve that infeasibility in a whole-body plan, then rebuild all support
    anchors. No root correction is applied after feet are planted.
    """
    from utils.body import native_from_motion
    import torch.nn.functional as F
    with torch.no_grad():
        native=native_from_motion(model,motion,vertices=False)[1]
        shoulder=native[:,:,[16,17]].detach()
        length=((native[:,:,[18,19]]-shoulder).norm(dim=-1)+(native[:,:,[20,21]]-native[:,:,[18,19]]).norm(dim=-1)+.08).detach()
        if getattr(model,'upper_body_v21_enabled',False):
            length=length-.04  # reserve a small reach margin before support/avoidance adjustments
        target=data['contact_points'].reshape(*motion.shape[:2],2,3).detach()
        active=data['contact_valid'].reshape(*motion.shape[:2],2)*data['frame_valid'][...,None]
        root=motion[...,322:325].detach()
    with torch.enable_grad():
        # Horizontal-only correction cannot reach a low pickup point, even
        # directly below a shoulder. Plan height here, before anchors/leg IK,
        # rather than stretching the collar and arm in the final contact solve.
        raw=torch.zeros(*motion.shape[:2],3,device=motion.device,requires_grad=True)
        opt=torch.optim.Adam([raw],lr=.02)
        for _ in range(180):
            opt.zero_grad(set_to_none=True)
            from mix.motion.refinement.arm_chain import reach_shift
            shift=reach_shift(raw)
            excess=F.relu((shoulder+shift[:,:,None]-target).norm(dim=-1)-length)
            hand=(excess.square()*active).sum(1)/active.sum(1).clamp_min(1)
            path=root+shift
            speed=torch.diff(path,dim=1)*30
            loss=300*(hand.mean()+hand.max())+shift.square().mean()+120*torch.diff(shift,n=2,dim=1).square().mean()+10*torch.diff(shift,dim=1).square().mean()
            loss+=15*F.relu(speed.norm(dim=-1)-1.6).square().mean()
            # Discourage correction-induced motion at the clip boundaries.
            loss+=10*(shift[:,1]-shift[:,0]).square().mean()+10*(shift[:,-1]-shift[:,-2]).square().mean()
            loss.backward();opt.step()
    shift=shift.detach()
    # Task correction needs an explicit approach/release tail too. An active-
    # frames-only objective otherwise drops a 20cm correction in a few frames.
    task=(active>.5).any(-1);extension=torch.zeros_like(shift)
    for b,start,end in segments(data['frame_valid']):
        for _,a,z in segments(~task[b:b+1,start:end]):
            a+=start;z+=start
            left=a>start and bool(task[b,a-1]);right=z<end and bool(task[b,z])
            if left and right and z-a<48:
                # A short release/re-contact gap connects the two corrections;
                # selecting the larger overlapping envelope would jump sides.
                u=torch.arange(1,z-a+1,device=shift.device,dtype=shift.dtype)/(z-a+1)
                w=u**3*(10+u*(-15+6*u))
                extension[b,a:z]=shift[b,a-1]+w[:,None]*(shift[b,z]-shift[b,a-1])
            else:
                if left:
                    hi=min(z,a+24);u=torch.arange(1,hi-a+1,device=shift.device,dtype=shift.dtype)/24
                    w=1-u**3*(10+u*(-15+6*u));extension[b,a:hi]=w[:,None]*shift[b,a-1]
                if right:
                    lo=max(a,z-24);u=(torch.arange(z-lo,device=shift.device,dtype=shift.dtype)+24-(z-lo))/24
                    w=u**3*(10+u*(-15+6*u));extension[b,lo:z]=w[:,None]*shift[b,z]
    shift=torch.where(task[...,None],shift,extension)
    result=motion.clone();result[...,322:325]+=shift
    return result,dict(root_shift_max_m_by_actor=shift.norm(dim=-1).amax(1).tolist(),
        root_vertical_shift_max_m_by_actor=shift[...,1].abs().amax(1).tolist(),
        vertical_reach_enabled=True,before_support_planning=True)
