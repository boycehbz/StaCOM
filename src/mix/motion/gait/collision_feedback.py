import numpy as np

import torch

from mix.motion.gait.mesh_collision_audit import load_mesh

from utils.hand_geometry import transform_points, motion_frame

def audit_with_feedback(vertices, data, hand_ids, per_frame=8, hand_tolerance=.002, hand_sides=None):
    import igl
    paths=data.get('object_mesh_path');supplied=data.get('_round6_mesh')
    if paths is None and supplied is None:
        return dict(exact_checked=False,exact_collision_max_m=0.,uncertain_near_vertices=0,exact_per_sequence=[]),None
    local=transform_points(vertices,motion_frame(data),data['obj_pose']).detach().cpu().numpy()
    valid=data['frame_valid'].detach().cpu().numpy()>.5
    ids=hand_ids.detach().cpu().numpy();hand_set=set(ids.tolist())
    side_lookup=np.full(local.shape[2],-1,dtype=np.int64)
    side_lookup[ids]=0 if hand_sides is None else hand_sides.detach().cpu().numpy()
    records=[];rows=[]
    for b in range(len(local)):
        mesh=supplied if supplied is not None else load_mesh(paths[b])
        v=np.asarray(mesh.vertices,dtype=np.float64);faces=np.asarray(mesh.faces,dtype=np.int64)
        frames=np.flatnonzero(valid[b]);pairs=np.flatnonzero(valid[b,:-1]&valid[b,1:])
        groups=[(local[b,frames],frames,np.arange(local.shape[2]),0.)]
        hands=local[b][:,ids]
        for alpha in (.25,.5,.75):
            groups.append(((1-alpha)*hands[pairs]+alpha*hands[pairs+1],pairs,ids,alpha))
        maximum=0.;uncertain=0;buckets={};frame_depth=np.zeros(local.shape[1])
        hand_depth=np.zeros(local.shape[1]);hand_uncertain=np.zeros(local.shape[1],dtype=bool)
        side_depth=np.zeros((local.shape[1],2));side_uncertain=np.zeros((local.shape[1],2),dtype=bool)
        for points,frame_ids,vertex_ids,alpha in groups:
            flat=points.reshape(-1,3).astype(np.float64);count=len(vertex_ids)
            for start in range(0,len(flat),65536):
                q=flat[start:start+65536]
                sq,_,nearest=igl.point_mesh_squared_distance(q,v,faces)
                distance=np.sqrt(np.maximum(sq,0));winding=np.abs(igl.fast_winding_number(v,faces,q))
                inside=winding>.85
                chunk_ids=vertex_ids[(start+np.arange(len(q)))%count]
                chunk_hand=np.isin(chunk_ids,ids)
                if inside.any():maximum=max(maximum,float(distance[inside].max()))
                inner=np.flatnonzero(inside)
                inner_frames=frame_ids[(start+inner)//count]
                np.maximum.at(frame_depth,inner_frames,distance[inner])
                if alpha>0:np.maximum.at(frame_depth,inner_frames+1,distance[inner])
                hi=np.flatnonzero(inside&chunk_hand)
                ht=frame_ids[(start+hi)//count]
                np.maximum.at(hand_depth,ht,distance[hi])
                hs=side_lookup[chunk_ids[hi]]
                np.maximum.at(side_depth,(ht,hs),distance[hi])
                if alpha>0:np.maximum.at(hand_depth,ht+1,distance[hi])
                if alpha>0:np.maximum.at(side_depth,(ht+1,hs),distance[hi])
                ambiguous=(winding>=.15)&(winding<=.85)&(distance<.025)
                uncertain+=int((ambiguous&(distance<.02)).sum())
                ui=np.flatnonzero(ambiguous&chunk_hand);ut=frame_ids[(start+ui)//count]
                hand_uncertain[ut]=True
                us=side_lookup[chunk_ids[ui]];side_uncertain[ut,us]=True
                if alpha>0:hand_uncertain[ut+1]=True
                if alpha>0:side_uncertain[ut+1,us]=True
                selected=np.flatnonzero(inside&(distance>np.where(chunk_hand,hand_tolerance,.002)))
                if not len(selected):continue
                index=start+selected;times=frame_ids[index//count];vids=vertex_ids[index%count]
                normals=(nearest[selected]-q[selected])/np.maximum(distance[selected,None],1e-9)
                for t in np.unique(times):
                    where=np.flatnonzero(times==t)
                    for is_hand in (False,True):
                        mask=np.array([int(vids[i]) in hand_set for i in where])==is_hand
                        candidates=where[mask]
                        if not len(candidates):continue
                        ranked=candidates[np.argsort(distance[selected[candidates]])[-per_frame:]]
                        bucket=buckets.setdefault((int(t),is_hand),[])
                        bucket.extend((float(distance[selected[i]]),b,int(t),int(vids[i]),alpha,nearest[selected[i]].tolist(),normals[i].tolist(),is_hand) for i in ranked)
                        buckets[(int(t),is_hand)]=sorted(bucket,key=lambda z:z[0],reverse=True)[:per_frame]
        rows.append(dict(depth=maximum,uncertain=uncertain,frame_depth=frame_depth.tolist(),
                         hand_depth=float(hand_depth.max()),hand_frame_depth=hand_depth.tolist(),
                         hand_uncertain_frames=hand_uncertain.tolist(),
                         hand_frame_depth_by_side=side_depth.tolist(),hand_uncertain_frames_by_side=side_uncertain.tolist()))
        for bucket in buckets.values():records.extend(bucket)
    audit=dict(exact_checked=True,exact_collision_max_m=max((r['depth'] for r in rows),default=0.),
               uncertain_near_vertices=sum(r['uncertain'] for r in rows),exact_per_sequence=rows,
               feedback_constraints=len(records))
    if not records:return audit,None
    device=vertices.device
    feedback={k:torch.tensor([r[i] for r in records],device=device,dtype=dtype)
              for k,i,dtype in [('batch',1,torch.long),('frame',2,torch.long),('vertex',3,torch.long),
                                ('alpha',4,vertices.dtype),('surface',5,vertices.dtype),('normal',6,vertices.dtype),('hand',7,torch.bool)]}
    return audit,feedback

def feedback_depth(vertices,data,feedback,phase=None):
    B,T=vertices.shape[:2]
    if feedback is None:return vertices.new_zeros(B,T)
    b,t,i=feedback['batch'],feedback['frame'],feedback['vertex']
    local=transform_points(vertices,motion_frame(data),data['obj_pose'])
    alpha=feedback['alpha'][:,None]
    point=local[b,t,i]*(1-alpha)+local[b,(t+1).clamp_max(T-1),i]*alpha
    depth=torch.relu(.001-((point-feedback['surface'])*feedback['normal']).sum(-1))
    if phase is not None:depth=depth*(feedback['hand'] if phase=='hand' else ~feedback['hand'])
    # Preserve a per-frame max for admission; optimizing squared maxima sends
    # a gradient to the currently deepest exact feedback point.
    result=vertices.new_zeros(B*T).scatter_reduce(0,b*T+t,depth,reduce='amax',include_self=True)
    return result.reshape(B,T)
