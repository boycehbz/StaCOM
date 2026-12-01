import hashlib

import multiprocessing

from concurrent.futures import ProcessPoolExecutor

import numpy as np

_POOL = None

_POOL_KEY = None

_FACES = None

_ALLOWED = None

def _initialize(faces, allowed):
    global _FACES, _ALLOWED
    _FACES, _ALLOWED = faces, allowed

def _query(task):
    import igl
    b, t, body, points, clearance, limit = task
    faces, allowed = _FACES, _ALLOWED
    mask=((points>=body.min(0)-clearance)&(points<=body.max(0)+clearance)).all(-1)
    q=points[mask]
    if not len(q):
        return 0., 0, []
    sq,ids,closest=igl.point_mesh_squared_distance(q,body,faces)
    winding=np.abs(igl.fast_winding_number(body,faces,q))
    dist=np.sqrt(np.maximum(sq,0));inside=winding>.85
    known=inside|(winding<.15)
    unknown=int((~known&allowed[ids]).sum())
    signed=np.where(inside,dist,-dist)
    usable=known&allowed[ids]
    depth=max(0,float(np.max(signed[usable]))) if usable.any() else 0.
    selected=np.flatnonzero(usable&(signed+clearance>0)&(dist>1e-8))
    selected=selected[np.argsort(signed[selected])[-limit:]]
    records=[]
    for k in selected:
        tri=faces[ids[k]];a,c,d=body[tri]
        u,v,w=c-a,d-a,closest[k]-a
        uu,uv,vv,wu,wv=np.dot(u,u),np.dot(u,v),np.dot(v,v),np.dot(w,u),np.dot(w,v)
        denom=uu*vv-uv*uv
        if abs(denom)<1e-16:continue
        beta=(vv*wu-uv*wv)/denom;gamma=(uu*wv-uv*wu)/denom
        bary=np.array([1-beta-gamma,beta,gamma])
        normal=(closest[k]-q[k])/dist[k]*(1 if inside[k] else -1)
        records.append((b,t,tri,bary,q[k],normal))
    return depth,unknown,records

def shutdown():
    global _POOL, _POOL_KEY
    if _POOL is not None:
        _POOL.shutdown(wait=True)
        _POOL = None
        _POOL_KEY = None

def query_frames(vertices, points, indices, faces, allowed, clearance, limit, workers=4):
    """Return results in original frame order; all thresholds are unchanged."""
    global _POOL, _POOL_KEY
    tasks=[(b,t,vertices[i],points[i],clearance,limit) for i,(b,t) in enumerate(indices)]
    if not tasks:
        return []
    if workers <= 1 or len(tasks) == 1:
        _initialize(faces,allowed)
        return [_query(task) for task in tasks]
    key=(workers,hashlib.sha256(faces.tobytes()+allowed.tobytes()).hexdigest())
    if _POOL_KEY != key:
        shutdown()
        _POOL=ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize,initargs=(faces,allowed))
        _POOL_KEY=key
    return list(_POOL.map(_query,tasks,chunksize=1))
