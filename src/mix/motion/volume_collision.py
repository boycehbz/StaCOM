import torch

from torch.nn import functional as F

from utils.distance import query_distance

VERSION = 'v53_volume_clearance'

SEGMENTS = ((0,3,.085,7), (3,6,.095,0), (6,9,.095,0), (9,12,.075,0),
            (1,4,.055,1), (2,5,.055,2), (4,7,.040,3), (5,8,.040,4))

@torch.no_grad()
def calibrated_radii(model):
    """Leg radii follow the neutral SMPL-X skin and taper along each bone.

Legacy 4/5.5cm radii are narrower than this mesh's shins/thighs. Quantiles
avoid isolated skin outliers; measurements are detached and cannot be gamed
by changing body shape or twisting a predicted leg during optimization.
"""
    body=model.smpl.model;joints=model.smpl.joint_decoder.joint_template
    vertices=body.v_template;dominant=body.lbs_weights.argmax(-1)
    radii=vertices.new_tensor([s[2] for s in SEGMENTS])[:,None].expand(-1,9).clone()
    u=torch.linspace(0,1,9,device=vertices.device,dtype=vertices.dtype)
    for index,(a,b,_,region) in enumerate(SEGMENTS):
        if region not in (1,2,3,4):continue
        points=vertices[dominant==a];axis=joints[b]-joints[a]
        projection=((points-joints[a])*axis).sum(-1)/axis.square().sum().clamp_min(1e-8)
        radius=(points-joints[a]-projection[:,None]*axis).norm(dim=-1)
        for sample,position in enumerate(u):
            values=radius[(projection-position).abs()<.16]
            if len(values)>=4:
                radii[index,sample]=torch.quantile(values,.8).clamp(.035,.13 if region<3 else .085)
    return radii

def capsule_depth(world, data, radii=None):
    u=torch.linspace(0.,1.,9,device=world.device,dtype=world.dtype)[None,None,:,None]
    points=torch.stack([world[:,:,a,None]*(1-u)+world[:,:,b,None]*u
                        for a,b,_,_ in SEGMENTS],2)
    shape=points.shape
    frame=data['motion_frame']
    local=torch.einsum('btji,btnj->btni',frame[...,:3,:3],
                       points.flatten(2,3)-frame[...,None,:3,3])
    signed,reliable=query_distance(local,data)
    signed=signed.reshape(*shape[:-1]);reliable=reliable.reshape(*shape[:-1])
    radius=(world.new_tensor([r for _,_,r,_ in SEGMENTS])[:,None] if radii is None else radii)[None,None]
    depth=(F.relu(radius-signed-.003)*reliable).amax(-1)
    zero=depth.sum(-1)*0
    return torch.stack([depth[...,[i for i,s in enumerate(SEGMENTS) if s[3]==r]].amax(-1)
                        if any(s[3]==r for s in SEGMENTS) else zero for r in range(8)],-1)

@torch.no_grad()
def horizontal_escape(world, data, radii=None):
    """Search nearby horizontal body placements, never invent a gait event.

Euclidean SDF gradients can point vertically through a board even though
root-height compensation is forbidden. A bounded search supplies the missing
horizontal direction; the pose/ground/contact optimizer still executes it.
"""
    from mix.motion.stability import smooth
    angles=torch.arange(16,device=world.device,dtype=world.dtype)*(2*torch.pi/16)
    directions=torch.stack((angles.cos(),angles*0,angles.sin()),-1)
    distances=world.new_tensor([.04,.08,.12,.18,.24,.32])
    offsets=torch.cat((world.new_zeros(1,3),(directions[:,None]*distances[None,:,None]).flatten(0,1)))
    u=torch.linspace(0.,1.,9,device=world.device,dtype=world.dtype)[None,None,:,None]
    centres=torch.stack([world[:,:,a,None]*(1-u)+world[:,:,b,None]*u for a,b,_,_ in SEGMENTS],2)
    proposed=centres[:,:,None]+offsets[None,None,:,None,None]
    frame=data['motion_frame']
    local=torch.einsum('btji,btnj->btni',frame[...,:3,:3],proposed.flatten(2,4)-frame[...,None,:3,3])
    signed,reliable=query_distance(local,data)
    signed=signed.reshape(*proposed.shape[:-1]);reliable=reliable.reshape_as(signed)
    radius=(world.new_tensor([r for _,_,r,_ in SEGMENTS])[:,None] if radii is None else radii)[None,None,None]
    depth=(F.relu(radius-signed-.003)*reliable).amax((-1,-2))
    center=(data['collision_lo']+data['collision_hi'])/2
    center=torch.einsum('btij,bj->bti',data['obj_pose'][...,:3,:3],center)+data['obj_pose'][...,:3,3]
    away=world[:,:,0]-center;away[...,1]=0
    # Penalize crossing toward the object's centre rather than pushing the
    # two actors onto the same side. Inference reads no recorded human root.
    inward=F.relu(-(away[:,:,None]*offsets[None,None]).sum(-1))
    score=12*(F.relu(depth-.01)/.05).square()+.35*(offsets.norm(dim=-1)/.10).square()+30*inward
    score=smooth(score,width=9,valid=data['frame_valid'])
    # Dynamic programming avoids flipping between equally short exits on
    # neighbouring frames. A small displacement is preferred at both ends;
    # the path still follows moving/rotating object geometry.
    transition=.7*(torch.cdist(offsets,offsets)/.08).square()
    value=score[:,0];parents=[]
    for t in range(1,score.shape[1]):
        candidates=value[:,:,None]+transition[None]
        best,parent=candidates.min(1);parents.append(parent)
        value=score[:,t]+best
    last=value.argmin(-1);sequence=[last]
    for parent in reversed(parents):
        last=parent.gather(1,last[:,None]).squeeze(1);sequence.append(last)
    chosen=offsets[torch.stack(list(reversed(sequence)),1)]
    original=depth[...,0]
    needed=F.max_pool1d(original[:,None],9,1,4)[:,0]>.025
    chosen=chosen*needed[...,None]*data['frame_valid'][...,None]
    return smooth(chosen,width=9,valid=data['frame_valid']),original

@torch.no_grad()
def prepare_recovery(guide, state, data):
    """Relocate a whole stance anchor, interpolating only existing swings."""
    from mix.motion.support_guidance import segments
    shift,depth=horizontal_escape(state['world'],data,state.get('volume_radii_v53'))
    if not hasattr(guide,'recovery_base_world_v53'):
        guide.recovery_base_world_v53=state['world'].detach().clone()
        guide.recovery_base_target_v53=guide.target.clone()
    base=guide.recovery_base_world_v53
    shift=state['world'][:,:,0]+shift-base[:,:,0]
    shift[...,1]=0
    shift=shift*(.32/shift.norm(dim=-1,keepdim=True).clamp_min(1e-8)).clamp_max(1)
    guide.recovery_goal_v53=base[:,:,0]+shift
    guide.recovery_limit_v53=(shift[..., [0,2]].norm(dim=-1)+.025).clamp(.02,.34)
    guide.recovery_mask_v53=torch.maximum((depth>.02).to(shift),
        getattr(guide,'recovery_mask_v53',torch.zeros_like(depth)))
    shifts=torch.zeros_like(guide.target)
    for actor in range(len(shift)):
        for foot in (0,1):
            mask=guide.stance[actor,:,foot].cpu().numpy()
            for start,end in segments(mask):
                indices=depth[actor,start:end]>.02
                value=shift[actor,start:end][indices] if indices.any() else shift[actor,start:end]*0
                offset=value.median(0).values[[0,2]]
                offset=offset*(.24/offset.norm().clamp_min(1e-8)).clamp_max(1)
                shifts[actor,start:end,foot]=offset
            for start,end in segments(~mask):
                if start==0 or end>=len(mask):continue
                u=torch.linspace(0,1,end-start+2,device=shift.device,dtype=shift.dtype)
                blend=10*u**3-15*u**4+6*u**5
                left,right=shifts[actor,start-1,foot].clone(),shifts[actor,end,foot].clone()
                shifts[actor,start-1:end+1,foot]=left+blend[:,None]*(right-left)
    guide.target=guide.recovery_base_target_v53+shifts
    guide.recovery_record_v53=dict(max_root_goal_m=shift.norm(dim=-1).amax(1).tolist(),
        max_anchor_relocation_m=shifts.norm(dim=-1).amax((1,2)).tolist(),new_events=0)
    if hasattr(guide,'prepare_foot_targets'):
        guide.prepare_foot_targets(state,data)

def recovery_admissible(before, after):
    """Per-person safety plus recovery; shallow redistribution isn't a pass.

Use severe (>2cm) mean depth as well as peak, rather than blocking all floor
recovery because a new 3mm touch appeared at another region. The returned
absolute quality remains independent and can still fail a recovered sample.
"""
    failed=[]
    for key,margin in dict(object_max=.003,pair_max=.003,floor_max=.003,
                           contact_excess=.005,slip=.003).items():
        base=before[key].clamp_min(.003) if key=='floor_max' else before[key]
        if not torch.isfinite(after[key]).all() or (after[key]>base+margin).any():failed.append(key)
    if (after['volume_severe_mean']>before['volume_severe_mean']+.003).any():
        failed.append('volume_severe_mean')
    # No worsening can be hidden by a different actor. A peak decrease OR a
    # mean decrease is required for actors with >3cm existing body collision.
    bad=before['object_max']>.03
    improved=(after['object_max']<before['object_max']-.0005)|(after['volume_severe_mean']<before['volume_severe_mean']-.0002)
    if (bad&~improved).any():failed.append('collision_not_reduced')
    return failed
