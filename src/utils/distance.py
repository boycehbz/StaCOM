from pathlib import Path

import hashlib

import numpy as np

import torch

import torch.nn.functional as F

from utils.hand_geometry import transform_points, motion_frame

def geometry_cache(mesh,root,resolution=64, *, return_key=False):
    import igl
    # Dataset meshes differ mostly in uniform scale: reuse normalized topology.
    vertices=np.asarray(mesh.vertices,dtype=np.float64)
    scale=float(np.linalg.norm(vertices,axis=-1).max())
    vertices=vertices/max(scale,1e-8)
    faces=np.asarray(mesh.faces,dtype=np.int64)
    digest=hashlib.sha256(np.round(vertices,5).tobytes()+faces.tobytes()+str(resolution).encode()).hexdigest()[:24]
    path=Path(root)/f'{digest}.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        lo=vertices.min(0)-.1;hi=vertices.max(0)+.1
        axes=[np.linspace(lo[i],hi[i],resolution) for i in range(3)]
        points=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        distances=[];reliabilities=[]
        for start in range(0,len(points),16384):
            q=points[start:start+16384]
            squared,_,_=igl.point_mesh_squared_distance(q,vertices,faces)
            winding=np.abs(igl.fast_winding_number(vertices,faces,q))
            inside=winding>.5
            reliable=(winding<.15)|(winding>.85)
            distances.append(np.sqrt(np.maximum(squared,0))*np.where(inside,-1,1))
            reliabilities.append(reliable.astype(np.float32))
        # grid_sample addresses W,H,D = x,y,z.
        grid=np.stack((np.concatenate(distances),np.concatenate(reliabilities))).reshape(2,resolution,resolution,resolution).transpose(0,3,2,1).copy().astype(np.float32)
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,grid=grid,lo=lo.astype(np.float32),hi=hi.astype(np.float32),watertight=np.asarray(mesh.is_watertight));tmp.replace(path)
    with np.load(path) as z:
        result = {'collision_grid':torch.from_numpy(z['grid'].copy()),'collision_lo':torch.from_numpy(z['lo'].copy()*scale),
                'collision_hi':torch.from_numpy(z['hi'].copy()*scale),'collision_scale':torch.tensor(scale,dtype=torch.float32),
                'collision_watertight':torch.tensor(bool(z['watertight']))}
        return (result, digest) if return_key else result

def query_distance(points,data):
    """Signed metres where winding is reliable; uncertain sign is never inside."""
    local=transform_points(points,motion_frame(data),data['obj_pose'])
    lo=data['collision_lo'][:,None,None];hi=data['collision_hi'][:,None,None]
    grid=2*(local-lo)/(hi-lo)-1
    values=F.grid_sample(data['collision_grid'],grid[:,:,None],align_corners=True,padding_mode='border',mode='bilinear')
    values=values[:,:, :,0,:].transpose(1,2) # B,T,2,V
    signed=values[:,:,0]*data['collision_scale'][:,None,None]
    reliable=(values[:,:,1]>.99)&(grid.abs()<=1).all(-1)
    # Outside grid is certainly outside the object bounding box.
    outside=(grid.abs()>1).any(-1)
    boxdistance=(torch.relu(lo-local)+torch.relu(local-hi)).norm(dim=-1)
    signed=torch.where(outside,boxdistance,signed)
    reliable=reliable|outside
    return signed,reliable

def collision_values(vertices,data,tolerance=.003):
    signed,reliable=query_distance(vertices,data)
    depth=torch.relu(-signed-tolerance)*reliable
    return depth, reliable

def self_collision(native):
    """Nonadjacent body capsules approximated by interior segment samples.

    Anatomical neighbours are excluded, preventing elbow/knee joints from
    being classified as self-intersections. Returns B,T pair penetration.
    """
    segments=((0,9,.10),(9,12,.10),(1,4,.055),(2,5,.055),(4,7,.04),(5,8,.04),
              (16,18,.04),(17,19,.04),(18,20,.03),(19,21,.03))
    pairs=((0,6),(0,7),(0,8),(0,9),(1,8),(1,9),(2,3),(4,5),(6,7),(8,9),(2,8),(3,9))
    u=torch.linspace(.2,.8,4,device=native.device,dtype=native.dtype)
    points=[native[:,:,a,None]*(1-u[None,:,None])+native[:,:,b,None]*u[None,:,None] for a,b,_ in segments]
    return torch.stack([torch.relu(segments[a][2]+segments[b][2]-torch.cdist(points[a],points[b]).amin((-1,-2))) for a,b in pairs],-1)
