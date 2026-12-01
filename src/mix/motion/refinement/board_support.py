import itertools

import torch

from mix.motion.pair.thin_object import build

from mix.motion.gait.toe_heel_integrated import segments

@torch.no_grad()
def region(motion,data):
    geometry=build(data,motion)
    if geometry is None:return None
    obj=data['obj_pose'];b,t=motion.shape[:2]
    signs=motion.new_tensor(list(itertools.product((-1.,1.),repeat=3)))
    local=signs[None]*geometry['half'][:,None]
    local=torch.einsum('bij,bnj->bni',geometry['transform'][:,:3,:3],local)+geometry['transform'][:,None,:3,3]
    world=torch.einsum('btij,bnj->btni',obj[...,:3,:3],local)+obj[...,None,:3,3]
    floor=torch.as_tensor(data['ground_height'],device=motion.device,dtype=motion.dtype)
    if floor.ndim==1:floor=floor[:,None]
    # Repaired boards can rest 13cm above the floor. Their low footprint
    # remains forbidden even when a foot does not penetrate the thin surface.
    floor=torch.broadcast_to(floor,(b,t));height=floor+.30
    enabled=(world[...,1].amin(-1)<height)&geometry['enabled'][:,None].bool()&data['frame_valid'].bool()
    normals=[];bounds=[]
    edges=[(i,j) for i in range(8) for j in range(i+1,8) if (signs[i]!=signs[j]).sum()==1]
    for actor in range(b):
        active=torch.where(enabled[actor])[0];first=int(active[0]) if len(active) else 0
        axes=obj[actor,first,:3,:3]@geometry['transform'][actor,:3,:3]
        broad=torch.argsort(geometry['half'][actor],descending=True)
        axis=next((axes[[0,2],i] for i in broad if axes[[0,2],i].norm()>.5),motion.new_tensor([1.,0.]))
        axis=axis/axis.norm();perp=torch.stack((-axis[1],axis[0]))
        # All four finite boundaries, not a single infinite forbidden side.
        normal=torch.stack((axis,-axis,perp,-perp));normals.append(normal)
        vertices=world[actor];dot=vertices[...,[0,2]]@normal.T
        bound=dot.masked_fill(vertices[...,1,None]>height[actor,:,None,None],-float('inf')).amax(1)
        for i,j in edges:
            p,q=vertices[:,i],vertices[:,j];den=q[:,1]-p[:,1]
            alpha=(height[actor]-p[:,1])/torch.where(den.abs()>1e-8,den,torch.ones_like(den))
            crosses=(den.abs()>1e-8)&(alpha>=0)&(alpha<=1)
            point=p+alpha[:,None]*(q-p)
            bound=torch.maximum(bound,(point[:,[0,2]]@normal.T).masked_fill(~crosses[:,None],-float('inf')))
        bounds.append(torch.where(enabled[actor,:,None],bound,torch.zeros_like(bound)))
    normals=torch.stack(normals);bounds=torch.stack(bounds)
    frame=data['motion_frame']
    root=torch.einsum('btij,btj->bti',frame[...,:3,:3],motion[...,322:325])+frame[...,:3,3]
    preferred=torch.zeros(b,t,dtype=torch.long,device=motion.device)
    for actor,a,z in segments(enabled):
        cost=(bounds[actor,a:z]+.20-root[actor,a:z][:,[0,2]]@normals[actor].T).clamp_min(0)
        preferred[actor,a:z]=cost[:min(5,z-a)].mean(0).argmin()
    return dict(normal=normals,bound=bounds,enabled=enabled,preferred=preferred)

@torch.no_grad()
def root_clearance(motion,data):
    area=region(motion,data)
    return motion,area,dict(enabled=area is not None,root_adjustment='two_leg_support_feasibility_only',finite_footprint=True)

@torch.no_grad()
def supports(targets,phase,events,area,actor,margin=.20):
    if area is None:return targets,events
    result=targets.clone();normal=area['normal'][actor]
    enabled=area['enabled'][actor,:len(result)];bound=area['bound'][actor,:len(result)]
    for side in (0,1):
        for _,a,z in segments((phase[:,side]==0)[None]):
            active=enabled[a:z]
            if not active.any():continue
            needed=bound[a:z]+margin-result[a:z,side][:,[0,2]]@normal.T
            overlap=(needed>0).all(-1)&active
            if not overlap.any():continue
            # Choose the nearest edge that clears the ENTIRE planted interval.
            required=needed[active].amax(0).clamp_min(0)
            cost=required.clone()
            if 'preferred' in area:
                preferred=area['preferred'][actor,a:z][active].mode().values
                cost+=.75*(torch.arange(4,device=result.device)!=preferred)
            edge=cost.argmin();shift=required[edge]*normal[edge]
            section=result[a:z,side].clone();section[:,[0,2]]+=shift
            result[a:z,side]=section
        for event in events:
            if event['side']!=side:continue
            a,z=event['start'],event['end'];u=torch.linspace(0,1,z-a+1,device=result.device)
            weight=u**3*(10+u*(-15+6*u))
            start=result[a,side].clone();end=result[z,side].clone()
            result[a:z+1,side]=start+(end-start)*weight[:,None]
            result[a:z+1,side,1]+=event['height_m']*torch.sin(torch.pi*u).pow(4)
            event['landing']=end.tolist();event['travel_m']=float((end-start)[[0,2]].norm())
    return result,events

@torch.no_grad()
def audit(model,motion,data,phase):
    """Check actual decoded low foot vertices, after ALL support/floor repairs."""
    area=region(motion,data)
    if area is None:return dict(enabled=False,passed=True,actors=[])
    from utils.body import native_from_motion
    from mix.motion.refinement.pose import world_points
    vertices=world_points(native_from_motion(model,motion)[0],data)
    floor=torch.as_tensor(data['ground_height'],device=motion.device,dtype=motion.dtype)
    if floor.ndim==1:floor=floor[:,None]
    floor=torch.broadcast_to(floor,motion.shape[:2]);rows=[]
    for b in range(len(motion)):
        counts=[]
        for s,ids in enumerate((model.left_foot_vertices,model.right_foot_vertices)):
            foot=vertices[b,:,ids]
            distance=foot[...,[0,2]]@area['normal'][b].T-area['bound'][b,:,None]
            inside=(distance<-.001).all(-1)&(foot[...,1]<floor[b,:,None]+.08)
            violation=inside.any(-1)&area['enabled'][b]&(phase[b,:,s]==0)
            counts.append(int(violation.sum()))
        rows.append(dict(actor=b,stance_foot_inside_low_solid_frames=counts,passed=not any(counts)))
    return dict(enabled=True,passed=all(r['passed'] for r in rows),actors=rows,
                scope='conservative finite footprint and actual stance feet; not full body collision')
