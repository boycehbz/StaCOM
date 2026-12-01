import torch

import torch.nn.functional as F

from utils.distance import query_distance

from utils.rotation_conversions import matrix_to_axis_angle, axis_angle_to_matrix, matrix_to_rotation_6d

NAMES=('body_sweep_clearance','hand_body_clearance','feet_surface_clearance')

class SelectedSurfaceDecoder(torch.nn.Module):
    """Same SMPL-X skinning as SparseHandDecoder, for explicit surface IDs."""
    def __init__(self,body,ids):
        super().__init__()
        self.register_buffer('template',body.v_template[ids],persistent=False)
        self.register_buffer('dirs',torch.cat((body.shapedirs,body.expr_dirs),-1)[ids],persistent=False)
        self.register_buffer('pose_dirs',body.posedirs.reshape(body.posedirs.shape[0],-1,3)[:,ids].flatten(1),persistent=False)
        self.register_buffer('weights',body.lbs_weights[ids],persistent=False)

    def forward(self,smpl,x):
        from utils.hand_geometry import SparseHandDecoder
        return SparseHandDecoder.forward(self,smpl,x)

def init(model,config):
    model.interaction_safety_enabled=bool(getattr(config,'interaction_safety_enabled',False))
    if not model.interaction_safety_enabled:return
    model.interaction_safety_weights=dict(body=4.,hand=3.,feet=2.)
    model.interaction_safety_weights.update(getattr(config,'interaction_safety_weights',{}))
    model.interaction_safety_solver_weights=dict(body=1.,hand=.75,feet=.5)
    model.interaction_safety_solver_weights.update(getattr(config,'interaction_safety_solver_weights',{}))
    if any(not 0<=v<float('inf') for v in model.interaction_safety_weights.values()):
        raise ValueError('Invalid safety weights')
    faces=torch.as_tensor(model.smpl.faces.astype('int64'),device=model.smpl.model.lbs_weights.device,dtype=torch.long)
    dominant=model.smpl.model.lbs_weights.argmax(-1)
    def subsample(ids,n):
        return ids[torch.linspace(0,len(ids)-1,min(n,len(ids)),device=ids.device).long()]
    # Torso and thighs; hands must not pass through either. Exclude arms so
    # adjacent wrist/forearm surfaces are not treated as forbidden contact.
    body=torch.isin(dominant,dominant.new_tensor([0,1,2,3,4,5,6,9,12,13,14]))
    bf=faces[body[faces].all(-1)]
    model.register_buffer('safety_body_faces',subsample(bf,1200),persistent=False)
    model.register_buffer('safety_body_points',subsample(body.nonzero().flatten(),512),persistent=False)
    for side,foot in enumerate(([7,10],[8,11])):
        mask=torch.isin(dominant,dominant.new_tensor(foot))
        model.register_buffer(f'safety_foot_faces_{side}',subsample(faces[mask[faces].all(-1)],400),persistent=False)
        model.register_buffer(f'safety_foot_points_{side}',subsample(mask.nonzero().flatten(),48),persistent=False)
        handmask=torch.isin(dominant,dominant.new_tensor([20+side]+list(range(25+15*side,40+15*side))))
        model.register_buffer(f'safety_hand_points_{side}',subsample(handmask.nonzero().flatten(),48),persistent=False)
    model.interaction_safety_sparse_decode=bool(getattr(config,'interaction_safety_sparse_decode',False))
    model.interaction_safety_chunk_size=max(1,int(getattr(config,'interaction_safety_chunk_size',16)))
    if model.interaction_safety_sparse_decode:
        model.safety_hand_decoder=SelectedSurfaceDecoder(model.smpl.model,torch.cat((model.safety_hand_points_0,model.safety_hand_points_1)))
        model.safety_body_decoder=SelectedSurfaceDecoder(model.smpl.model,model.safety_body_points)
    model.posture_loss_names+=NAMES

def surface_signed(points,triangles,chunk_size=16):
    """Closest of eight centroid-near triangles, differentiable within a face.

    Chunk frames to bound memory. Positive means the outward side of the local
    surface. Very distant faces are excluded by callers, since this is not SDF.
    """
    shape=points.shape[:-2];P=points.shape[-2]
    p=points.reshape(-1,P,3);tri=triangles.reshape(-1,triangles.shape[-3],3,3)
    signed=[];dist=[]
    chunk_size=max(1,int(chunk_size))
    for start in range(0,len(p),chunk_size):
        q=p[start:start+chunk_size];f=tri[start:start+chunk_size]
        with torch.no_grad():
            ids=torch.cdist(q.detach(),f.detach().mean(-2)).topk(min(8,f.shape[1]),largest=False).indices
        batch=torch.arange(len(q),device=q.device)[:,None,None]
        near=f[batch,ids];a,b,c=near.unbind(-2);query=q[:,:,None]
        ab=b-a;ac=c-a;normal=F.normalize(torch.cross(ab,ac,dim=-1),dim=-1)
        plane=query-((query-a)*normal).sum(-1,keepdim=True)*normal
        ap=plane-a
        d00=(ab*ab).sum(-1);d01=(ab*ac).sum(-1);d11=(ac*ac).sum(-1)
        d20=(ap*ab).sum(-1);d21=(ap*ac).sum(-1)
        denom=(d00*d11-d01*d01).clamp_min(1e-16)
        u=(d11*d20-d01*d21)/denom;v=(d00*d21-d01*d20)/denom
        inside=(u>=0)&(v>=0)&(u+v<=1)
        choices=[plane]
        for aa,bb in ((a,b),(b,c),(c,a)):
            edge=bb-aa;alpha=((query-aa)*edge).sum(-1,keepdim=True)/edge.square().sum(-1,keepdim=True).clamp_min(1e-12)
            choices.append(aa+alpha.clamp(0,1)*edge)
        choices=torch.stack(choices,-2)
        sq=(query[...,None,:]-choices).square().sum(-1)
        sq[...,0]=sq[...,0].masked_fill(~inside,torch.inf)
        best=sq.detach().argmin(-1)
        closest=choices.gather(-2,best[...,None,None].expand(*best.shape,1,3)).squeeze(-2)
        distances=(query-closest).norm(dim=-1)
        face=distances.detach().argmin(-1)
        d=distances.gather(-1,face[...,None]).squeeze(-1)
        sign=(((query-closest)*normal).sum(-1).gather(-1,face[...,None]).squeeze(-1)>=0).detach()
        signed.append(torch.where(sign,d,-d));dist.append(d)
    return torch.cat(signed).reshape(*shape,P),torch.cat(dist).reshape(*shape,P)

def local_terms(model,vertices,native,hand_scope=True,hand_vertices=None,hand_points=None):
    """Per-frame energies and diagnostic depths; body fixed for hand objective."""
    body=vertices[:,:,model.safety_body_faces]
    hand_vertices=vertices if hand_vertices is None else hand_vertices
    hands=(hand_vertices[:,:,torch.cat((model.safety_hand_points_0,model.safety_hand_points_1))]
           if hand_points is None else hand_points)
    chunk_size=getattr(model,'interaction_safety_chunk_size',16)
    hs,hd=surface_signed(hands,body.detach() if hand_scope else body,chunk_size)
    hand_error=F.relu(.003-hs)*(hd.detach()<.12)
    feet=[vertices[:,:,getattr(model,f'safety_foot_points_{s}')] for s in (0,1)]
    signs=[]
    for s in (0,1):
        signed,distance=surface_signed(feet[s],vertices[:,:,getattr(model,f'safety_foot_faces_{1-s}')],chunk_size)
        signs.append(F.relu(.008-signed)*(distance.detach()<.10))
    foot_error=torch.cat(signs,-1)
    # Geometry separation works in every phase. The existing 12cm stance term
    # remains responsible for comfortable spacing, not for mesh intersection.
    energy=lambda e:(e/.02).square().topk(min(8,e.shape[-1]),dim=-1).values.mean(-1)
    return dict(hand=energy(hand_error),feet=energy(foot_error),
                hand_depth=F.relu(-hs).mul(hd.detach()<.12).amax(-1),
                feet_excess=foot_error.amax(-1))

def mid_motion(model,x):
    r=model.rotations(x);delta=matrix_to_axis_angle(r[:,:-1].transpose(-1,-2)@r[:,1:])
    rot=r[:,:-1]@axis_angle_to_matrix(.5*delta)
    mid=(x[:,:-1]+x[:,1:])*.5
    return torch.cat((matrix_to_rotation_6d(rot).flatten(-2),mid[...,model.pose_dim:]),-1)

def mid_data(data,T):
    result=dict(data)
    for name in ('obj_pose','motion_frame'):
        if name not in data:continue
        pose=data[name];r=pose[...,:3,:3]
        delta=matrix_to_axis_angle(r[:,:-1].transpose(-1,-2)@r[:,1:])
        m=(pose[:,:-1]+pose[:,1:])*.5
        m=m.clone();m[...,:3,:3]=r[:,:-1]@axis_angle_to_matrix(.5*delta)
        result[name]=m
    result['frame_valid']=data['frame_valid'][:,:-1]*data['frame_valid'][:,1:]
    return result

def body_energy(model,vertices,data,selected=False):
    from mix.motion.gait.root_workspace import fine_geometry
    points=vertices if selected else vertices[:,:,model.safety_body_points]
    signed,known=query_distance(points,fine_geometry(data))
    error=F.relu(.008-signed)*known
    return ((error/.03).square()+.2*error/.03).topk(16,dim=-1).values.mean(-1)

def terms(model,x,vertices,native,data,sweep=True,training_hand=False):
    hand_vertices=hand_points=None
    sparse=getattr(model,'interaction_safety_sparse_decode',False)
    if training_hand:
        from mix.motion.gait.interaction_losses import scoped_hand_input
        from utils.body import native_from_motion
        if sparse:hand_points,_=model.safety_hand_decoder(model.smpl,scoped_hand_input(model,x))
        else:hand_vertices,_=native_from_motion(model,scoped_hand_input(model,x))
    local=local_terms(model,vertices,native,hand_vertices=hand_vertices,hand_points=hand_points)
    body=body_energy(model,vertices,data)
    if sweep and x.shape[1]>1:
        from utils.body import native_from_motion
        from mix.motion.gait.pelvis_relative_legs import fixed_shape_motion
        mid=mid_motion(model,fixed_shape_motion(model,x))
        mv,_=(model.safety_body_decoder(model.smpl,mid) if sparse else native_from_motion(model,mid))
        between=body_energy(model,mv,mid_data(data,x.shape[1]),selected=sparse)
        body=body+.5*F.pad(between*data['frame_valid'][:,1:]*data['frame_valid'][:,:-1],(1,0))
    return dict(body=body,**local)

def losses(model,x,data,t,vertices,native):
    if not getattr(model,'interaction_safety_enabled',False):return {}
    values=terms(model,x,vertices,native,data,training_hand=True)
    mask=data['frame_valid'];time=model.time_weight(t)[:,None] if t is not None else 1.
    result={}
    for key,name in zip(('body','hand','feet'),NAMES):
        result[name+'_loss']=(values[key]*mask*time).sum()/mask.sum().clamp_min(1)*model.interaction_safety_weights[key]
    return result
