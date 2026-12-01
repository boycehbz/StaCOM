import torch

from torch.nn import functional as F

from mix.motion.objectives.raw_constraints import reduce_channels, robust

from utils.hand_geometry import transform_points

from utils.distance import collision_values

from mix.motion.gait.locomotion import world_points

WEIGHTS = dict(object=3., pair=2., self=2., side=1.)

SEGMENTS = ((0,3,.10),(3,9,.11),(9,12,.10),(1,4,.07),(2,5,.07))

def scoped_input(motion):
    scope=torch.zeros_like(motion[0,0])
    for j in (0,1,2,3,4,5,6,9):scope[6*j:6*j+6]=1
    scope[322:325]=1
    return motion.detach()+(motion-motion.detach())*scope

def install(model):
    if hasattr(model,'body_standing_v24_vertices'):return
    from mix.motion.objectives.object_penetration import body_region_indices
    ids,groups=body_region_indices(model.smpl.model,96,.10,False,1e-5)
    model.register_buffer('body_standing_v24_vertices',ids[groups<3],persistent=False)
    model.register_buffer('body_standing_v24_groups',groups[groups<3],persistent=False)

def capsule_depth(world):
    u=torch.linspace(.15,.85,8,device=world.device,dtype=world.dtype)
    points=torch.stack([world[:,:,a,None]*(1-u[None,None,:,None])+world[:,:,b,None]*u[None,None,:,None] for a,b,_ in SEGMENTS],2)
    radius=world.new_tensor([r for _,_,r in SEGMENTS])
    distance=torch.cdist(points[0::2].flatten(2,3),points[1::2].flatten(2,3))
    distance=distance.reshape(*points[0::2].shape[:2],5,8,5,8).amin((3,5))
    pair=F.relu(radius[:,None]+radius[None,:]-distance).flatten(-2).repeat_interleave(2,0)
    # Upper torso versus thighs and opposite thighs; adjoining pelvis excluded.
    own=torch.stack([F.relu(radius[a]+radius[b]-torch.cdist(points[:,:,a],points[:,:,b]).amin((-1,-2))) for a,b in ((2,3),(2,4),(3,4))],-1)
    return pair,own

@torch.no_grad()
def side_evidence(data):
    valid=data['frame_valid']
    contacts=data.get('conditioning_contact_points',data['contact_points']).reshape(*valid.shape,2,3)
    active=data.get('conditioning_contact_valid',data['contact_valid']).reshape(*valid.shape,2)*valid[...,None]
    local=transform_points(contacts,data['motion_frame'],data['obj_pose'])
    center=(local*active[...,None]).sum(2)/active.sum(2).clamp_min(1)[...,None]
    # Remove world vertical, then aggregate in the moving object's frame.
    rotation=data['obj_pose'][...,:3,:3]
    radial=torch.einsum('btij,btj->bti',rotation,center)
    radial[...,1]=0
    length=radial.norm(dim=-1)
    unit=torch.einsum('btji,btj->bti',rotation,F.normalize(radial,dim=-1))
    weight=(active.sum(-1)>0).to(valid)*(length>.08).to(valid)
    mean=(unit*weight[...,None]).sum(1)/weight.sum(1).clamp_min(1)[:,None]
    coherence=mean.norm(dim=-1)
    direction=F.normalize(mean,dim=-1)
    usable=(coherence>.70)&(weight.sum(1)>=3)
    # Do not impose a fixed side on a real crossing, even if the mean is clear.
    agreement=(unit*direction[:,None]).sum(-1)
    usable &= ((agreement<.15)&(weight>0)).sum(1)==0
    direction=torch.einsum('btij,bj->bti',rotation,direction)
    direction[...,1]=0
    usable_frame=direction.norm(dim=-1)>.5
    direction=F.normalize(direction,dim=-1)
    # Smooth contact-neighbourhood envelope; no fixed pose in long noncontact.
    envelope=active.amax(-1).clone()
    for lag in range(1,min(13,valid.shape[1])):
        strength=1-lag/13
        envelope[:,lag:]=torch.maximum(envelope[:,lag:],active.amax(-1)[:,:-lag]*strength)
        envelope[:,:-lag]=torch.maximum(envelope[:,:-lag],active.amax(-1)[:,lag:]*strength)
    return direction,envelope*valid*usable[:,None]*usable_frame

def geometry(model,motion,data):
    from utils.foot_geometry import raw_rotations
    from utils.rotation_conversions import matrix_to_axis_angle
    install(model)
    x=scoped_input(motion)
    output=model.smpl.output(x[...,312:322].reshape(-1,10),matrix_to_axis_angle(raw_rotations(x)).reshape(-1,156),x[...,322:325].reshape(-1,3))
    vertices=output.vertices.reshape(*x.shape[:2],-1,3)[:,:,model.body_standing_v24_vertices]
    native=output.joints.reshape(*x.shape[:2],-1,3)
    fine=dict(data)
    for key in ('grid','lo','hi','scale','watertight'):
        fine['collision_'+key]=data['training_body_collision_'+key]
    depth,reliable=collision_values(vertices,fine,tolerance=.003)
    world=world_points(native,data)
    pair,own=capsule_depth(world)
    if x.shape[1]>1:
        mask=data['frame_valid'][:,1:]*data['frame_valid'][:,:-1]
        mid={k:(v[:,:-1] if k in ('obj_pose','motion_frame','frame_valid') else v) for k,v in fine.items()}
        local=transform_points(vertices,data['motion_frame'],data['obj_pose'])
        points=transform_points((local[:,1:]+local[:,:-1])*.5,mid['obj_pose'],mid['motion_frame'])
        dep,_=collision_values(points,mid,tolerance=.003)
        depth=torch.maximum(depth,torch.cat((dep*mask[...,None],torch.zeros_like(depth[:,-1:])),1))
        p,s=capsule_depth((world[:,1:]+world[:,:-1])*.5)
        pair=torch.maximum(pair,torch.cat((p*mask[...,None],torch.zeros_like(pair[:,-1:])),1))
        own=torch.maximum(own,torch.cat((s*mask[...,None],torch.zeros_like(own[:,-1:])),1))
    region=torch.stack([depth[...,model.body_standing_v24_groups==i].amax(-1) for i in range(3)],-1)
    direction,side_mask=side_evidence(data)
    signed=((world[:,:,0]-data['obj_pose'][...,:3,3])*direction).sum(-1)
    return dict(object=region,pair=pair,self=own,side=F.relu(.08-signed),side_mask=side_mask,reliable=reliable)

def losses(model,motion,data):
    g=geometry(model,motion,data);valid=data['frame_valid']
    return {'body24_'+k+'_loss':WEIGHTS[k]*reduce_channels(robust(g[k]/(.05 if k=='side' else .03)),g['side_mask'] if k=='side' else valid) for k in WEIGHTS}
