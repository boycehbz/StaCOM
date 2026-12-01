"""Experimental root_step_v4: actual pelvis-rotation-neutral articulation.

Canonical points = R_pelvis^T (p_world - pelvis_world). The full 3-D root
rotation, rather than yaw or subtracting pelvis Y alone, is removed. Targets
and a root-travel clock are detached. No inference lock, GT support list or
leg-loss gradient into root/shape/upper outputs is introduced.
"""
import torch
import torch.nn.functional as F


def canonical(world,root_rotation):
    return torch.einsum('tji,tnj->tni',root_rotation.detach(),world-world[:,:1])


@torch.no_grad()
def schedule(reference_world,fps,settings):
    """Expected phases from root travel, never from predicted foot success.

    A planned transfer is an instruction, not an observed landing. Landing
    quality is measured separately; failure does not permanently nominate one
    leg as the supporting leg for all subsequent attempts.
    """
    from mix.motion.gait.root_step_gait import _smooth_np
    import numpy as np
    n=len(reference_world);w=reference_world.cpu().numpy()
    root=_smooth_np(w[:,0][:,[0,2]])
    leg=float(np.clip(np.mean(np.linalg.norm(w[:,[1,2]]-w[:,[4,5]],axis=-1)+np.linalg.norm(w[:,[4,5]]-w[:,[7,8]],axis=-1)),.45,1.2))
    phase=np.zeros((n,2),np.float32);swing=np.zeros((n,2),bool)
    events=[];a=0;side=0;minimum=max(4,round(settings.min_duration_s*fps));maximum=round(settings.max_duration_s*fps)
    while a<n:
        z=min(n-1,a+maximum)
        distance=np.linalg.norm(root[a:z+1]-root[a],axis=-1)
        if distance[-1]<settings.travel_trigger_m or z-a<minimum:
            a+=1;continue
        cross=np.where(distance>=leg*settings.step_leg_ratio)[0]
        duration=int(np.clip(cross[0] if len(cross) else maximum,minimum,maximum))
        end=min(n-1,a+duration)
        u=np.linspace(0,1,end-a+1,dtype=np.float32)
        phase[a:end+1,side]=u;phase[a:end+1,1-side]=1-u
        swing[a:end+1,side]=True
        events.append(dict(start=a,end=end,side=side,scheduled=True,confirmed=None))
        a=end+1;side=1-side
    sw=torch.as_tensor(swing,device=reference_world.device)
    return dict(phase=reference_world.new_tensor(phase),swing_mask=sw,support=(~sw).to(reference_world),events=events,leg_m=leg)


def _mean_mask(error,mask):
    while error.ndim>mask.ndim:error=error.mean(-1)
    return (error*mask).sum()/mask.sum().clamp_min(1)


def articulation_terms(local,reference_local,world,gt_world,rot,gt_rot,pp,floor,fps):
    from mix.motion.gait.root_step_gait import phase_reference
    refs,rots,found=phase_reference(reference_local,gt_rot,pp)
    foot=torch.stack((local[:,[60,61,62]],local[:,[63,64,65]]),1)
    desired=torch.stack((refs[0][:,[60,61,62]],refs[1][:,[63,64,65]]),1).detach()
    sw=pp['swing_mask'].to(local);support=pp['support'];zero=local.sum()*0
    # A single retimed GT articulation supplies toe, heel, knee and ankle
    # targets. It is independent of the generated root's tilt or displacement.
    robust=lambda e,scale:F.smooth_l1_loss(e/scale,torch.zeros_like(e),beta=.4,reduction='none')
    height=robust(foot[...,1]-desired[...,1],.05).mean()
    forward=robust(foot[...,2]-desired[...,2],.08).mean()
    actual_diff=foot[:,0,2,1]-foot[:,1,2,1]
    target_diff=desired[:,0,2,1]-desired[:,1,2,1]
    difference=robust(actual_diff-target_diff,.05).mean()
    velocity=zero;accel=zero
    if len(local)>1:
        velocity=robust((torch.diff(foot,dim=0)-torch.diff(desired,dim=0))*fps,.5).mean()
    if len(local)>2:
        # Residual acceleration, not zero-motion preference. Natural target
        # lift/landing acceleration is retained; extra foot oscillation costs.
        accel=robust((torch.diff(foot,n=2,dim=0)-torch.diff(desired,n=2,dim=0))*fps**2,8.).mean()
    chain=[];rotation=[];pitch=[]
    for side,ids in enumerate(((1,4,7,10),(2,5,8,11))):
        a=local;b=refs[side];edges=list(zip(ids[:-1],ids[1:]))
        pa=torch.stack([F.normalize(a[:,v]-a[:,u],dim=-1) for u,v in edges],1)
        pb=torch.stack([F.normalize(b[:,v]-b[:,u],dim=-1) for u,v in edges],1)
        chain.append(((pa-pb)/.5).square().mean())
        ix=(0,2,4,6) if side==0 else (1,3,5,7)
        rotation.append(robust(rot[:,ix]-rots[side][:,ix],.25).mean())
        # Pitch in the canonical pelvis frame; heel cannot rise to evade it.
        allowed=F.relu(desired[:,side,:2,1]-desired[:,side,2:3,1])+.015
        gap=foot[:,side,:2,1]-foot[:,side,2:3,1].detach()
        pitch.append((F.relu(gap-allowed)/.025).square().mean())
    world_foot=torch.stack((world[:,[60,61,62]],world[:,[63,64,65]]),1)
    # World-ground support: normal locomotion moves the pelvis OVER a stationary
    # support point. Never freeze that point in a moving pelvis coordinate frame.
    still=zero;anchored=zero
    if len(local)>1:
        pair=support[1:]*support[:-1]
        v=torch.diff(world_foot,dim=0)*fps
        still=_mean_mask(robust(v,.25),pair)
    for side in (0,1):
        mask=support[:,side].bool();starts=torch.where(mask & ~F.pad(mask[:-1],(1,0),value=False))[0].tolist()
        ends=torch.where(mask & ~F.pad(mask[1:],(0,1),value=False))[0].tolist()
        for a,z in zip(starts,ends):
            if z>a:
                anchor=world_foot[a,side].detach()
                anchored=anchored+robust(world_foot[a:z+1,side][:,:,[0,2]]-anchor[:,[0,2]],.05).mean()/(max(len(pp['events']),1)+1)
    y=world_foot[...,1]-floor
    # Calibrate each marker's support band from GT rather than pretend markers
    # are exact sole vertices. There are no GT support membership labels.
    ground_offsets=torch.quantile(gt_world[:,[60,61,62,63,64,65],1].detach()-floor,.1,dim=0).reshape(2,3).clamp(-.015,.025)
    band=.015
    down=robust(F.relu(y-ground_offsets[None]-band),.05)
    down=_mean_mask(down,support)
    penetration=robust(F.relu(-.005-y),.05).mean()
    # Whole-foot lateral safety with a modest ankle margin; an enclosing-box
    # 4cm gap inflated stance width in v3. Fore-aft motion remains free.
    # SMPL-X canonical +X points toward anatomical LEFT. Do not assume the
    # right-minus-left convention of walk_revised's custom horizontal frame.
    right_sign=torch.sign((reference_local[:,2,0]-reference_local[:,1,0]).mean()).detach()
    width=(local[:,8,0]-local[:,7,0])*right_sign
    separation=(F.relu(.08-width)/.05).square().mean()
    terms=dict(step_foot_trajectory=height+.75*forward+1.5*difference+.15*velocity+.10*accel,
        step_toe_pitch=torch.stack(pitch).mean(),
        step_chain_coordination=torch.stack(chain).mean(),step_chain_rotation=torch.stack(rotation).mean(),
        step_ground_contact=down+penetration+.5*still+.25*anchored,
        step_foot_separation=separation)
    diagnostics=dict(heel_difference=difference,forward=forward,height=height,
        residual_velocity=velocity,residual_acceleration=accel,world_support_velocity=still,world_support_anchor=anchored,
        desired=desired,found=found,phase_reference=refs,phase_rotation=rots)
    return terms,diagnostics


def losses(model,x,data,t,target_native):
    from mix.motion.gait.pelvis_relative_legs import leg_native,LEG_ROTATIONS
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait import root_step_gait as base
    from utils.rotation_conversions import matrix_to_rotation_6d
    native=leg_native(model,x);world=world_points(native,data)
    gt=world_points(target_native.detach(),data).detach()
    # _encode_motion restores cached GT pose into the same motion-frame
    # convention; GT joints themselves are supplied by the training cache.
    gx=model._encode_motion(data).detach()
    rotations=model.rotations(x);grot=model.rotations(gx).detach()
    frame=data.get('motion_frame',data['obj_pose'])[...,:3,:3].detach()
    root=(frame@rotations[:,:,0].detach());groot=(frame@grot[:,:,0]).detach()
    legrot=matrix_to_rotation_6d(rotations[:,:,LEG_ROTATIONS]);gtleg=matrix_to_rotation_6d(grot[:,:,LEG_ROTATIONS])
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
    floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,world.shape[:2])
    sums={k:x.sum()*0 for k in base.NAMES};count=0;tw=model.time_weight(t)
    for b,a,z in base.old.segments(data['frame_valid']):
        p=world[b,a:z];g=gt[b,a:z]
        local=canonical(p,root[b,a:z]);gc=canonical(g,groot[b,a:z]).detach()
        pp=schedule(g,model.motion_fps,model.root_step_settings)
        if getattr(model,'toe_heel_objective_version',None)=='root_step_v5':
            from mix.motion.gait.root_step_lift import articulation_terms as lift_terms
            vals,_=lift_terms(local,gc,p,g,legrot[b,a:z],gtleg[b,a:z],pp,floor[b,a],model.motion_fps,model.root_lift_settings,getattr(model,'root_stance_settings',None))
        else:
            vals,_=articulation_terms(local,gc,p,g,legrot[b,a:z],gtleg[b,a:z],pp,floor[b,a],model.motion_fps)
        for k,v in vals.items():sums[k]+=v*(z-a)*tw[b]
        count+=z-a
    weights=base.gains(model)
    return {k+'_loss':v/max(count,1)*weights[k]*model.toe_heel_total_scale*model.root_step_loss_scale for k,v in sums.items()}


@torch.no_grad()
def metrics(model,native,target_native,data,prefix=''):
    from mix.motion.gait.locomotion import world_points
    from mix.motion.gait.root_step_gait import old
    w=world_points(native,data);g=world_points(target_native.detach(),data)
    speed=[];planned=0
    for b,a,z in old.segments(data['frame_valid']):
        pp=schedule(g[b,a:z],model.motion_fps,model.root_step_settings)
        planned+=len(pp['events'])
        feet=w[b,a:z,60:66].reshape(z-a,2,3,3)
        if z-a>1:
            pair=pp['support'][1:]*pp['support'][:-1]
            v=(feet[1:]-feet[:-1])*model.motion_fps
            speed.append(_mean_mask(v.norm(dim=-1),pair))
    slip=float(torch.stack(speed).mean()) if speed else 0.
    return {prefix+'scheduled_support_marker_speed_mps':slip,
            prefix+'scheduled_steps':planned,
            prefix+'walk_coordination_score':slip*100}
