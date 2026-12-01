import numpy as np

import torch

import torch.nn.functional as F

@torch.no_grad()
def plan(world, floor, fps, s):
    from mix.motion.gait.root_step_gait import _smooth_np
    w=world.detach().cpu().numpy();n=len(w);floor=float(torch.as_tensor(floor).flatten()[0])
    root=_smooth_np(w[:,0][:,[0,2]])
    lat=_smooth_np((w[:,2]-w[:,1])[:,[0,2]])
    lat/=np.maximum(np.linalg.norm(lat,axis=-1,keepdims=True),1e-6)
    forward=np.stack((-lat[:,1],lat[:,0]),-1)
    leg=float(np.clip(np.mean(np.linalg.norm(w[:,[1,2]]-w[:,[4,5]],axis=-1)+np.linalg.norm(w[:,[4,5]]-w[:,[7,8]],axis=-1)),.45,1.2))
    width=float(np.clip(np.mean(np.linalg.norm(w[:,2]-w[:,1],axis=-1))*.5+.015,.08,.15))
    footlen=float(np.clip(np.median(np.linalg.norm(w[:,[60,63]]-w[:,[62,65]],axis=-1)),.12,.24))
    toe=np.stack((w[:,[60,61]].mean(1),w[:,[63,64]].mean(1)),1)
    marks=w[:,[[60,61,62],[63,64,65]]]
    speed=np.concatenate((np.zeros((1,2)),np.linalg.norm(np.diff(marks,axis=0),axis=-1).max(-1)*fps),0)
    anchor=toe[0][:,[0,2]].copy();yaw=np.tile(forward[0],(2,1))
    pos=np.zeros((n,2,2,3),np.float32);support=np.ones((n,2),np.float32)
    phase=np.zeros((n,2),np.float32);mask=np.zeros((n,2),bool)
    states=np.zeros((n,2),np.int64);envelope=np.zeros((n,2),np.float32);events=[]
    t=0;side=0;nominal=max(4,round(s.max_duration_s*fps));wait=max(1,round(s.handoff_wait_s*fps))
    while t<n:
        future=min(n-1,t+nominal)
        if np.linalg.norm(root[future]-root[t])<s.travel_trigger_m or future-t<round(s.min_duration_s*fps):
            for h in range(2):
                pos[t,h,0,[0,2]]=anchor[h];pos[t,h,1,[0,2]]=anchor[h]-yaw[h]*footlen
            pos[t,:,:,1]=floor+.005
            t+=1;continue
        dist=np.linalg.norm(root[t:future+1]-root[t],axis=-1)
        crossing=np.where(dist>=leg*s.step_leg_ratio)[0]
        duration=int(np.clip(crossing[0] if len(crossing) else nominal,round(s.min_duration_s*fps),nominal))
        end=min(n-1,t+duration);stop=min(n-1,end+wait)
        # Root is an input only. If its prescribed motion out-reaches the old
        # support, abandon that anchor explicitly instead of stretching forever.
        recovery=np.linalg.norm(root[t]-anchor[1-side])>s.reach_leg_ratio*leg
        if recovery:
            anchor[1-side]=toe[t,1-side,[0,2]];yaw[1-side]=forward[t]
        target=root[end]+lat[end]*width*(-1 if side==0 else 1)+forward[end]*.05
        delta=target-anchor[1-side];norm=np.linalg.norm(delta);cap=s.reach_leg_ratio*leg
        clipped=norm>cap
        if clipped:target=anchor[1-side]+delta*cap/norm
        start=anchor[side].copy();stride=np.linalg.norm(target-start)
        clearance=float(np.clip(.02+.12*stride,s.clearance_min_m,s.clearance_max_m))
        confirmed=False;first_check=end
        if s.contact_geometry_v3:
            first_check=t+round(duration*.65)
        # Contact is an observed event, separate from tracking the desired XZ
        # footprint. Requiring an exact procedural footprint rejects even GT.
        for k in range(first_check+s.landing_hold_frames-1,stop+1):
            sl=slice(k-s.landing_hold_frames+1,k+1)
            low=(np.abs(marks[sl,side,:,1]-floor)<=s.landing_height_m).all()
            near=(np.linalg.norm(toe[sl,side][:,[0,2]]-target,axis=-1)<=s.landing_distance_m).all()
            slow=(speed[sl,side]<=s.landing_speed_mps).all()
            if s.contact_geometry_v3:
                # Count a transfer only after the ENTIRE moving foot has
                # actually left the floor for consecutive frames. A low but
                # unmoved foot is not a completed step.
                high=(marks[t:k+1,side,:,1].min(-1)-floor)>.025
                lifted=any(high[j:j+s.landing_hold_frames].all()
                    for j in range(max(0,len(high)-s.landing_hold_frames+1)))
                reachable=(np.linalg.norm(toe[sl,side][:,[0,2]]-root[sl],axis=-1)<=leg*s.reach_leg_ratio).all()
                accept=low and slow and lifted and reachable
            else:
                accept=low and near and slow
            if accept:
                confirmed=True;stop=k
                # Retiming the single envelope to actual touchdown prevents
                # an early confirmed landing from retaining an upward target.
                if s.contact_geometry_v3:end=k
                break
        for k in range(t,stop+1):
            u=float(np.clip((k-t)/max(end-t,1),0,1));ease=u*u*(3-2*u)
            arc=np.sin(np.pi*u)**2 if u<1 else 0.
            moving=(1-ease)*start+ease*target
            direction=(1-ease)*yaw[side]+ease*forward[end];direction/=max(np.linalg.norm(direction),1e-6)
            for h in range(2):
                p=moving if h==side else anchor[h];f=direction if h==side else yaw[h]
                pos[k,h,0,[0,2]]=p;pos[k,h,1,[0,2]]=p-f*footlen
                pos[k,h,:,1]=floor+.005+(clearance*arc if h==side else 0.)
            phase[k,side]=u;phase[k,1-side]=1-u
            mask[k,side]=u<1
            support[k,side]=float(u>=1)
            states[k,side]=1 if u<.35 else 2 if u<.65 else 3 if u<1 else 4
            envelope[k,side]=arc
        events.append(dict(start=t,nominal_end=end,end=stop,side=side,confirmed=confirmed,
            timeout=not confirmed,reach_clipped=bool(clipped),recovery_rebase=bool(recovery),
            stride_m=float(stride),clearance_m=clearance,
            outcome='confirmed_transfer' if confirmed else 'retry_same_leg',
            contact_uses_plan_distance=not s.contact_geometry_v3))
        if confirmed:
            # Use observed touchdown, not an unachieved future point, as anchor.
            anchor[side]=toe[stop,side,[0,2]];yaw[side]=forward[end];side=1-side
        else:
            anchor[side]=toe[stop,side,[0,2]];yaw[side]=forward[stop]
        t=stop+1
    return dict(positions=world.new_tensor(pos),support=world.new_tensor(support),
        phase=world.new_tensor(phase),swing_mask=torch.as_tensor(mask,device=world.device),
        states=torch.as_tensor(states,device=world.device),envelope=world.new_tensor(envelope),
        floor=world.new_tensor(floor),events=events,leg_m=leg)

def sequence_terms(world,gt_body,gt_rotation,pred_body,pred_rotation,pp,fps,s):
    from mix.motion.gait.root_step_gait import sequence_terms as legacy
    from dataclasses import replace
    # Reuse only morphology and toe-pitch, leaving archived v1/v2 untouched.
    values,found=legacy(world,gt_body,gt_rotation,pred_body,pred_rotation,pp,fps,replace(s,phase_consistent_v3=False))
    toe=world[:,[[60,61],[63,64]]];heel=world[:,[62,65]]
    p=torch.stack((toe.mean(2),heel),2);target=pp['positions'];floor=pp['floor']
    swing=pp['swing_mask'].to(world.dtype);support=pp['support']
    # XZ anchors on every valid frame, for both heel and forefoot.
    horizontal=((p[...,[0,2]]-target[...,[0,2]])/.05).square().mean()
    all_y=torch.cat((toe[...,1],heel[...,1,None]),-1)
    wanted=target[...,0,1,None]
    upper=wanted+s.swing_overshoot_m*pp['envelope'][...,None]
    # Same envelope at onset/apex/descent. Prefer modest overshoot, penalize low
    # heel AND each toe; no positive minimum lingering through touchdown.
    height=(2*(F.relu(wanted-all_y)/.05).square()+.5*(F.relu(all_y-upper)/.05).square())
    height=(height*swing[...,None]).sum()/(swing.sum()*3).clamp_min(1)
    velocity=world.sum()*0
    if len(world)>1:
        velocity=.10*((torch.diff(p,dim=0)-torch.diff(target,dim=0))*fps/.5).square().mean()
    values['step_foot_trajectory']=horizontal+height+velocity
    # Support/landing uses one ground band for all three points; no swing-foot
    # grounding term. Penetration remains active at every phase.
    planted=(F.relu(all_y-floor-s.support_heel_tolerance_m)/.05).square()
    planted=(planted*support[...,None]).sum()/(support.sum()*3).clamp_min(1)
    penetrating=(F.relu(floor-.005-all_y)/.05).square().mean()
    # Highest support landmark is included: heel-up/toe-down cannot pass.
    values['step_ground_contact']=planted+penetrating
    # Lateral-only foot envelopes: toes, heel and ankle. Does not penalize
    # fore-aft separation or dictate the root yaw/translation.
    left=pred_body[:,[7,60,61,62],0].amax(-1)
    right=pred_body[:,[8,63,64,65],0].amin(-1)
    values['step_foot_separation']=(F.relu(s.foot_separation_margin_m-(right-left))/.05).square().mean()
    return values,found
