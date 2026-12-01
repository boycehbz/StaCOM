"""Inference-only preservation of generated swing clearance, with root fixed.

This is not a new walking teacher. A three-frame median rejects single-frame
spikes; the per-event low-frequency height envelope retains its measured peak.
Support and touchdown are not lifted. Geometry is re-audited by the caller.
"""
import torch
import torch.nn.functional as F


def enabled(model):
    cfg=getattr(model,'v3_plan_authority_settings',{})
    return cfg.get('leg_postprocess',True) and cfg.get('preserve_swing_height',False)


def smoothness(q,valid):
    # Same white-noise energy as the previous .25*D2 penalty, but D4 leaves
    # constant acceleration/jerk trajectories alone and attenuates broad
    # strides much less. No cost on velocity or on absolute foot height.
    if q.shape[1]<5:return q.sum()*0
    d=q[:,4:]-4*q[:,3:-1]+6*q[:,2:-2]-4*q[:,1:-3]+q[:,:-4]
    mask=valid[:,4:]*valid[:,3:-1]*valid[:,2:-2]*valid[:,1:-3]*valid[:,:-4]
    return (d.square().sum(-1)*mask).sum()/mask.sum().clamp_min(1)*(.25*6/70)


@torch.no_grad()
def envelope(sole,plan,valid):
    target=torch.zeros_like(sole);table=plan['book_table']
    for b in range(len(sole)):
        n=int(valid[b].sum())
        for k in range(int(table['count'][b])):
            start,end=float(table['start'][b,k]),float(table['end'][b,k])
            a=max(0,int(start)+1);z=min(n,int(torch.ceil(table['end'][b,k])))
            if z-a<3:continue
            side=int(table['side'][b,k])
            h=sole[b,a:z,side].clamp_min(0)
            median=F.pad(h[None,None],(1,1),mode='replicate').unfold(-1,3,1).median(-1).values
            smooth=F.avg_pool1d(F.pad(median,(2,2),mode='replicate'),5,1).flatten()
            # Keep a sustained peak, not an isolated noisy maximum.
            smooth=smooth*(median.max()/smooth.max().clamp_min(1e-8))
            t=torch.arange(a,z,device=sole.device,dtype=sole.dtype)
            taper=torch.ones_like(t)
            if start>=0:taper*=((t-start)/3).clamp(0,1)
            if end<n:taper*=((end-t)/3).clamp(0,1)
            target[b,a:z,side]=torch.maximum(target[b,a:z,side],smooth*taper)
    swing=(plan['state'].detach().argmax(-1)!=0)&(valid[...,None]>.5)
    return target*swing


def preservation_cost(sole,target):
    # One-sided: there is no pull down to this reference amplitude.
    from mix.motion.gait.walkpredict import robust
    return 20*robust(F.relu(target-sole-.001),.01).mean(-1)


@torch.no_grad()
def restore(model,x,data,target):
    from utils.body import native_from_motion
    from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
    from mix.motion.gait.plan_gt_teacher import local_points,adapt_rotations
    from mix.motion.gait.trajectory_step_plan import yaw_axes
    from utils.rotation_conversions import matrix_to_rotation_6d
    result=x.clone();plane=ground_plane(data,model.ground_height)
    swing=(model.last_gait_plan['state'].argmax(-1)!=0)&(data['frame_valid'][...,None]>.5)
    protected=(target>0)&swing
    reach_errors=[]
    for _ in range(3):
        vertices,native=native_from_motion(model,result)
        sole=foot_heights(vertex_heights(vertices,plane),model.left_foot_vertices,model.right_foot_vertices)
        deficit=F.relu(target-sole)*protected
        if float(deficit.max())<.0002:break
        rotations=model.rotations(result)
        points=local_points(native,rotations[:,:,0])
        up=(yaw_axes(rotations[:,:,0]).transpose(-1,-2)@plane[...,:3,None]).squeeze(-1)
        goal=points[:,:,[7,8]]+up[:,:,None]*deficit[...,None]
        corrected,reach=adapt_rotations(rotations,points,goal,preserve_height=True)
        reach_errors.append(float(reach.max()))
        for side in (0,1):
            active=deficit[...,side]>.0001
            for j in (1+side,4+side,7+side):
                result[...,6*j:6*j+6]=torch.where(active[...,None],
                    matrix_to_rotation_6d(corrected[:,:,j]),result[...,6*j:6*j+6])
    vertices,_=native_from_motion(model,result)
    sole=foot_heights(vertex_heights(vertices,plane),model.left_foot_vertices,model.right_foot_vertices)
    metrics=dict(swing_height_preservation_enabled=True,
        swing_height_residual_max_cm=float((F.relu(target-sole)*protected).max()*100),
        swing_height_projection_root_unchanged=bool(torch.equal(x[...,:6],result[...,:6]) and
                                                    torch.equal(x[...,312:325],result[...,312:325])),
        swing_height_projection_reach_error_max_cm=max(reach_errors,default=0.)*100)
    return result,metrics
