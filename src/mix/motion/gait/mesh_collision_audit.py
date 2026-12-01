from functools import lru_cache

from pathlib import Path

import numpy as np

from utils.hand_geometry import motion_frame,transform_points

@lru_cache(maxsize=32)
def load_mesh(path):
    import trimesh
    return trimesh.load(Path(path),force='mesh',process=False)

def exact_collision_audit(vertices,data,hand_ids):
    import igl
    local=transform_points(vertices,motion_frame(data),data['obj_pose']).detach().cpu().numpy()
    valid=data['frame_valid'].detach().cpu().numpy()>.5
    mesh_paths=data.get('object_mesh_path')
    supplied=data.get('_round6_mesh')
    if mesh_paths is None and supplied is None:
        return {'exact_checked':False,'exact_collision_max_m':None,'uncertain_near_vertices':None}
    rows=[]
    for b in range(len(vertices)):
        mesh=supplied if supplied is not None else load_mesh(mesh_paths[b])
        v=np.asarray(mesh.vertices,dtype=np.float64);faces=np.asarray(mesh.faces,dtype=np.int64)
        endpoint=local[b,valid[b]].reshape(-1,3)
        ids=hand_ids.detach().cpu().numpy()
        hands=local[b][:,ids]
        pair=valid[b,1:]&valid[b,:-1]
        # All body vertices at sampled frames; dense hand vertices additionally
        # at quarter-frame intervals. This remains a sampled collision audit.
        swept=np.concatenate([((1-a)*hands[:-1]+a*hands[1:])[pair].reshape(-1,3) for a in (.25,.5,.75)],axis=0)
        points=np.concatenate((endpoint,swept),0).astype(np.float64)
        maximum=0.;uncertain=0
        for start in range(0,len(points),65536):
            q=points[start:start+65536]
            sq,_,_=igl.point_mesh_squared_distance(q,v,faces)
            distance=np.sqrt(np.maximum(sq,0))
            winding=np.abs(igl.fast_winding_number(v,faces,q))
            inside=winding>.85
            if inside.any():maximum=max(maximum,float(distance[inside].max()))
            uncertain+=int(((winding>=.15)&(winding<=.85)&(distance<.02)).sum())
        rows.append({'depth':maximum,'uncertain':uncertain})
    return {'exact_checked':True,'exact_collision_max_m':max(r['depth'] for r in rows),
            'uncertain_near_vertices':sum(r['uncertain'] for r in rows),'exact_per_sequence':rows}
