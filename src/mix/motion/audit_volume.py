import numpy as np

def object_samples(mesh, count=6000):
    rng=np.random.default_rng(53)
    triangles=np.asarray(mesh.triangles)
    ids=rng.choice(len(triangles),count,p=mesh.area_faces/mesh.area_faces.sum())
    u=rng.random((count,2));u[u.sum(-1)>1]=1-u[u.sum(-1)>1]
    return triangles[ids,0]+u[:,:1]*(triangles[ids,1]-triangles[ids,0])+u[:,1:]*(triangles[ids,2]-triangles[ids,0])
