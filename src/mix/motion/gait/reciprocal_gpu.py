import torch

def nearest_triangle(points, triangles):
    a,b,c=triangles.unbind(-2)
    ab,ac=b-a,c-a;ap=points[...,None,:]-a
    uu=(ab*ab).sum(-1);uv=(ab*ac).sum(-1);vv=(ac*ac).sum(-1)
    pu=(ap*ab).sum(-1);pv=(ap*ac).sum(-1)
    denom=(uu*vv-uv.square()).clamp_min(1e-16)
    beta=(vv*pu-uv*pv)/denom;gamma=(uu*pv-uv*pu)/denom
    bary=torch.stack((1-beta-gamma,beta,gamma),-1)
    projection=(triangles*bary[...,None]).sum(-2)
    distance=(projection-points[...,None,:]).square().sum(-1)
    distance=distance.masked_fill((bary<0).any(-1),float('inf'))
    distances=[distance];coords=[bary]
    for u,v,i,j in ((a,b,0,1),(b,c,1,2),(c,a,2,0)):
        edge=v-u
        alpha=((points[...,None,:]-u)*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-16)
        alpha=alpha.clamp(0,1);p=u+alpha[...,None]*edge
        distances.append((p-points[...,None,:]).square().sum(-1))
        co=torch.zeros_like(bary);co[...,i]=1-alpha;co[...,j]=alpha;coords.append(co)
    d,index=torch.stack(distances,-1).min(-1)
    allbary=torch.stack(coords,-2)
    closest_bary=allbary.gather(-2,index[...,None,None].expand(*index.shape,1,3)).squeeze(-2)
    return d,closest_bary

@torch.no_grad()
def feedback_gpu(model,vertices,data,stride=1):
    from mix.motion.gait.unified_body_spacing import object_samples
    cfg=model.unified_body_spacing_settings
    B,T,V,_=vertices.shape;points=object_samples(data,int(cfg['object_samples']),vertices)
    valid=data['frame_valid']>.5;selected=valid.clone();selected[:]=False;selected[:,::stride]=valid[:,::stride]
    frame_ids=selected.flatten().nonzero().flatten()
    flat_v=vertices.detach().reshape(-1,V,3);flat_p=points.reshape(B*T,-1,3)
    depth=vertices.new_zeros(B*T);ambiguous_frames=torch.zeros(B*T,device=vertices.device,dtype=torch.bool)
    chunks={k:[] for k in ('batch','frame','triangle','bary','point','normal')}
    faces=model.reciprocal_faces;adj=model.reciprocal_vertex_faces
    chunk = int(getattr(model, 'reciprocal_query_chunk_frames', 8))
    if chunk < 1:
        raise ValueError('reciprocal_query_chunk_frames must be positive')
    for start in range(0,len(frame_ids),chunk):
        ids=frame_ids[start:start+chunk];v=flat_v[ids];p=flat_p[ids];N,P=p.shape[:2]
        near=torch.cdist(p,v).topk(16,largest=False).indices
        face_ids=adj[near].flatten(-2);exists=face_ids>=0;face_ids=face_ids.clamp_min(0)
        tri_ids=faces[face_ids]
        tri=v[torch.arange(N,device=v.device)[:,None,None,None],tri_ids]
        ds,bary=nearest_triangle(p,tri);ds=ds.masked_fill(~exists,float('inf'))
        best_dist,which=ds.min(-1)
        face_id=face_ids.gather(-1,which[...,None]).squeeze(-1)
        chosen_tri=faces[face_id]
        chosen_bary=bary.gather(-2,which[...,None,None].expand(N,P,1,3)).squeeze(-2)
        surface=(v[torch.arange(N,device=v.device)[:,None,None],chosen_tri]*chosen_bary[...,None]).sum(-2)
        # Smooth vertex pseudonormals for edge/vertex nearest points; the
        # oriented face normal for a nearest point in a triangle interior.
        all_tri=v[:,faces]
        fn=torch.cross(all_tri[:,:,1]-all_tri[:,:,0],all_tri[:,:,2]-all_tri[:,:,0],dim=-1)
        vn=torch.zeros_like(v)
        for k in range(3):vn.scatter_add_(1,faces[:,k][None,:,None].expand(N,-1,3),fn)
        vn=torch.nn.functional.normalize(vn,dim=-1)
        vertex_normal=(vn[torch.arange(N,device=v.device)[:,None,None],chosen_tri]*chosen_bary[...,None]).sum(-2)
        face_normal=fn[torch.arange(N,device=v.device)[:,None],face_id]
        normal=torch.where((chosen_bary>1e-5).all(-1)[...,None],face_normal,vertex_normal)
        normal=torch.nn.functional.normalize(normal,dim=-1)
        distance=best_dist.clamp_min(0).sqrt();inside=((p-surface)*normal).sum(-1)<0
        inside &= ((p>=v.amin(1)[:,None])&(p<=v.amax(1)[:,None])).all(-1)
        # Overlapping body surfaces can defeat a nearest pseudonormal sign:
        # the point is outside one thigh but inside the other. If nearby faces
        # disagree, use the original winding-number query on that frame.
        candidate_normals=torch.cross(tri[...,1,:]-tri[...,0,:],tri[...,2,:]-tri[...,0,:],dim=-1)
        candidate_inside=((p[...,None,:]-tri[...,0,:])*candidate_normals).sum(-1)<0
        close=exists&(ds<=(distance[...,None]+cfg['clearance_m']).square())
        disagreement=((candidate_inside&close).any(-1)&~inside&model.reciprocal_face_allowed[face_id])
        ambiguous_frames[ids]=disagreement.any(-1)
        signed=torch.where(inside,distance,-distance)
        allowed=model.reciprocal_face_allowed[face_id]
        depth[ids]=torch.where(allowed,signed.clamp_min(0),0.).amax(-1)
        active=allowed&(signed+cfg['clearance_m']>0)&(distance>1e-8)
        scores=signed.masked_fill(~active,float('-inf'))
        top,idx=scores.topk(min(int(cfg['feedback_points_per_frame']),P),dim=-1)
        ni=torch.arange(N,device=v.device)[:,None].expand_as(idx);keep=torch.isfinite(top)
        ni=ni[keep];idx=idx[keep]
        global_ids=ids[ni]
        chunks['batch'].append(global_ids//T);chunks['frame'].append(global_ids%T)
        chunks['triangle'].append(chosen_tri[ni,idx]);chunks['bary'].append(chosen_bary[ni,idx])
        chunks['point'].append(p[ni,idx])
        # Use the exact closest displacement as the local residual normal;
        # pseudonormal is only used for the discrete inside/outside decision.
        away=(surface-p)/distance.clamp_min(1e-8)[...,None]
        away=away*torch.where(inside,1.,-1.)[...,None]
        chunks['normal'].append(away[ni,idx])
    result=dict(sampled_depth=depth.reshape(B,T),unknown=None,checked_frames=len(frame_ids),stride=stride,
                backend='gpu_local_triangles_pseudonormal')
    for k,parts in chunks.items():
        if parts:result[k]=torch.cat(parts)
        else:result[k]=vertices.new_empty((0,3) if k in ('triangle','bary','point','normal') else (0,),dtype=torch.long if k in ('batch','frame','triangle') else vertices.dtype)
    if ambiguous_frames.any():
        from mix.motion.gait.unified_body_spacing import feedback_exact
        exact_data=dict(data,frame_valid=ambiguous_frames.reshape(B,T).to(vertices))
        exact=feedback_exact(model,vertices,exact_data)
        keep=~ambiguous_frames[result['batch']*T+result['frame']]
        for k in chunks:result[k]=torch.cat((result[k][keep],exact[k]),0)
        result['sampled_depth']=torch.where(ambiguous_frames.reshape(B,T),exact['sampled_depth'],result['sampled_depth'])
    result['exact_fallback_frames']=int(ambiguous_frames.sum())
    return result
