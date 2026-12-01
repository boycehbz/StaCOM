import numpy as np

from preprocessing.omomo.compute_contacts import get_mesh_data as get_shared_mesh_data, nearest_surface, cache_name

def get_mesh_data(data_root, obj_rel, mesh_cache):
    path, data = get_shared_mesh_data(data_root, obj_rel, mesh_cache)
    if 'normal_repair_count' not in data:
        normals = data['normals'].copy()
        bad = np.flatnonzero(np.linalg.norm(normals, axis=-1) < 1e-8)
        mesh = data['mesh']
        good = np.flatnonzero(np.linalg.norm(normals, axis=-1) > .5)
        for vertex in bad:
            faces = mesh.vertex_faces[vertex]
            faces = faces[faces >= 0]
            faces = faces[mesh.area_faces[faces] > 1e-12]
            if len(faces):
                normals[vertex] = mesh.face_normals[faces[np.argmax(mesh.area_faces[faces])]]
            elif len(good):
                nearest = good[np.argmin(np.linalg.norm(data['vertices'][good]-data['vertices'][vertex],axis=-1))]
                normals[vertex] = normals[nearest]
            else:
                raise ValueError(f'Mesh has no usable normals: {path}')
        data['normals'] = normals
        data['normal_repair_count'] = len(bad)
    return path, data
