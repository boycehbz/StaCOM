"""Conservative oriented-box collision for solid thin objects only.

The enclosing box is a safety proxy, not a replacement contact target or
an assertion that the input mesh is a perfect cuboid. Exact mesh audit remains.
"""
import torch
import trimesh
from utils.hand_geometry import transform_points,motion_frame


def build(data,like):
    paths=data.get('object_mesh_path')
    if not paths:return None
    transforms=[];halves=[];enabled=[]
    for path in paths:
        mesh=trimesh.load(path,force='mesh',process=False);box=mesh.bounding_box_oriented
        half=box.primitive.extents/2
        thin=bool(mesh.is_watertight and min(half)*2<.05 and min(half)/max(half)<.1
                  and abs(mesh.volume)/box.volume>.65)
        transforms.append(torch.as_tensor(box.primitive.transform.copy(),device=like.device,dtype=like.dtype))
        halves.append(torch.as_tensor(half.copy(),device=like.device,dtype=like.dtype));enabled.append(thin)
    if not any(enabled):return None
    return dict(transform=torch.stack(transforms),half=torch.stack(halves),enabled=like.new_tensor(enabled))


def signed_distance(points,half):
    q=points.abs()-half
    return q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0)


def depth(vertices,data,geometry,clearance=.001):
    if geometry is None:return vertices.new_zeros(vertices.shape[:-1])
    local=transform_points(vertices,motion_frame(data),data['obj_pose'])
    box=geometry['transform']
    p=torch.einsum('bij,btnj->btni',box[:,:3,:3].transpose(-1,-2),local-box[:,None,None,:3,3])
    distance=signed_distance(p,geometry['half'][:,None,None])
    value=torch.relu(clearance-distance)
    if p.shape[1]>1:
        for alpha in (.25,.5,.75):
            mid=(1-alpha)*p[:,:-1]+alpha*p[:,1:]
            dep=torch.relu(clearance-signed_distance(mid,geometry['half'][:,None,None]))
            pair=data['frame_valid'][:,:-1]*data['frame_valid'][:,1:]
            dep=dep*pair[...,None]
            value=torch.maximum(value,torch.nn.functional.pad(dep,(0,0,0,1)))
            value=torch.maximum(value,torch.nn.functional.pad(dep,(0,0,1,0)))
    return value*geometry['enabled'][:,None,None]*data['frame_valid'][...,None]
