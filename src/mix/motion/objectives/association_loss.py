import math

from mix.motion.gait import pelvis_relative_legs

LOSS_NAMES = ('chain_nodes','chain_angles','chain_velocity','chain_bilateral')

GROUPS = ((4,5),(7,8),(10,11),(60,61,62,63,64,65))

LEFT = (4,7,10,60,61,62)

RIGHT = (5,8,11,63,64,65)

SETTINGS = dict(position_scale_m=.05, angle_scale_degrees=15.,
                velocity_scale_mps=.5, angular_velocity_scale_radps=2.,
                component_weight=.25, joint_ids=list(pelvis_relative_legs.LEG_ROTATIONS),
                position_groups=[list(x) for x in GROUPS])

def reduce(v, valid, time):
    v=v.mean(tuple(range(2,v.ndim)))
    return (v*valid*time[:,None]).sum()/valid.sum().clamp_min(1)

def rotation_error(a,b,scale_rad):
    # Squared chordal angle, exactly 1 at a rotation difference of scale_rad.
    return (a-b).square().sum((-1,-2))/(8*math.sin(scale_rad/2)**2)

def extra_losses(model,x,data,t,target_native):
    p=pelvis_relative_legs.relative_points(pelvis_relative_legs.leg_native(model,x),data)
    g=pelvis_relative_legs.relative_points(target_native.detach(),data).detach()
    valid=data['frame_valid'].to(x);pairs=valid[:,1:]*valid[:,:-1]
    time=model.time_weight(t)
    nodes=x.sum()*0.;linear_velocity=x.sum()*0.
    for ids in GROUPS:
        a,b=p[:,:,ids],g[:,:,ids]
        nodes=nodes+reduce(.5*((a-b)/SETTINGS['position_scale_m']).square(),valid,time)/len(GROUPS)
        delta=((a[:,1:]-a[:,:-1])-(b[:,1:]-b[:,:-1]))*model.motion_fps
        linear_velocity=linear_velocity+reduce(.5*(delta/SETTINGS['velocity_scale_mps']).square(),pairs,time)/len(GROUPS)
    # Only local hip/knee/ankle/foot rotations enter this term. The GT target
    # is available only inside training and diagnostic losses.
    r=model.rotations(x)[:,:,pelvis_relative_legs.LEG_ROTATIONS]
    target=model.rotations(model._encode_motion(data).detach())[:,:,pelvis_relative_legs.LEG_ROTATIONS].detach()
    angles=reduce(.5*rotation_error(r,target,math.radians(SETTINGS['angle_scale_degrees'])),valid,time)
    dr=r[:,:-1].transpose(-1,-2)@r[:,1:]
    dg=target[:,:-1].transpose(-1,-2)@target[:,1:]
    angular_velocity=reduce(.5*rotation_error(dr,dg,SETTINGS['angular_velocity_scale_radps']/model.motion_fps),pairs,time)
    velocity=(linear_velocity+angular_velocity)*.5
    # Same-time left/right spatial relationship, NOT a new support list or
    # prescribed cadence. Temporal alignment is provided by velocity above.
    pd=p[:,:,LEFT]-p[:,:,RIGHT];gd=g[:,:,LEFT]-g[:,:,RIGHT]
    bilateral=reduce(.5*((pd-gd)/SETTINGS['position_scale_m']).square(),valid,time)
    return {name+'_loss':val*SETTINGS['component_weight'] for name,val in zip(LOSS_NAMES,(nodes,angles,velocity,bilateral))}
