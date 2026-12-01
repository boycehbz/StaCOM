import numpy as np

import trimesh

from aitviewer_core.aitviewer.headless import HeadlessRenderer

from aitviewer_core.aitviewer.renderables.meshes import Meshes

from aitviewer_core.aitviewer.renderables.spheres import Spheres

from aitviewer_core.aitviewer.scene.material import Material

def load_clean_mesh(path):
    return clean_mesh(trimesh.load(path, force='mesh', process=False))


def clean_mesh(mesh):
    """读取 OBJ 并移除渲染用冗余几何。

    部分数据集 OBJ（如 plasticbox）每个三角面存在两层完全共面的重复面
    （F/V 约 3.6，而非实体网格的 2.0）。光栅化时重合面会逐像素深度竞争
    （z-fighting），让视频里物体出现密集明暗碎片，看起来像“点云噪点”。
    这里只做可视化清理：按顶点位置(1e-5)合并、去掉共面重复三角面，并倾向
    保留法线朝外的绕序。不改变 Pred/GT/接触数据与坐标。
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces)
    # 顶点位置去重（紧凑顶点表）
    _, compact = np.unique(np.round(vertices, 5), axis=0, return_inverse=True)
    # 每个三角面用“排序后的顶点 id”作为键，得到重复共面组
    keys = np.sort(compact[faces], axis=1)
    groups = {}
    for face_id, key in enumerate(keys):
        groups.setdefault(tuple(key), []).append(face_id)
    center = vertices.mean(axis=0)
    keep = []
    for key, face_ids in groups.items():
        best = face_ids[0]
        if len(face_ids) > 1:
            scores = []
            for face_id in face_ids:
                tri = vertices[faces[face_id]]
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                norm = np.linalg.norm(normal) + 1e-12
                scores.append(((tri.mean(axis=0) - center) @ normal) / norm)
            best = face_ids[int(np.argmax(scores))]
        keep.append(best)
    keep = np.sort(np.array(keep))
    unique_positions, inverse = np.unique(
        np.round(vertices, 5), axis=0, return_inverse=True
    )
    cleaned = trimesh.Trimesh(
        vertices=unique_positions,
        faces=inverse[faces[keep]],
        process=False,
    )
    # Position merging can collapse tiny triangles to a line/point. Those
    # produce NaNs in nearest-triangle queries and invalid render normals.
    cleaned.update_faces(cleaned.nondegenerate_faces())
    cleaned.remove_unreferenced_vertices()
    return cleaned

def world_vertices(mesh, trajectory):
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    vertices_h = np.ones((len(vertices), 4), dtype=np.float32)
    vertices_h[:, :3] = vertices
    return np.stack(
        [(pose @ vertices_h.T).T[:, :3] for pose in trajectory],
        axis=0,
    )

class ContactSpheres(Spheres):
    @Spheres.current_frame_id.setter
    def current_frame_id(self, frame_id):
        # AITViewer skips all updates for a one-frame sequence. A contact
        # active at exactly one physical frame must still toggle visibility.
        if self.n_frames == 1 and self._enabled_frames is not None:
            self._internal_frame_id = int(np.clip(frame_id, 0, len(self._enabled_frames) - 1))
            self._current_frame_id = 0
            self.enabled = bool(self._enabled_frames[self._internal_frame_id])
        else:
            Spheres.current_frame_id.fset(self, frame_id)

def make_spheres(points, valid, color, radius, name):
    """One independently enabled node per hand; invalid frames draw nothing."""
    nodes = []
    for hand, hand_name in enumerate(('left', 'right')):
        mask = valid[:, 0, hand] > 0.5
        if not mask.any():
            continue
        # AITViewer enabled_frames maps global frames to this compact sequence.
        nodes.append(ContactSpheres(
            points[mask, 0, hand][:, None, :],
            enabled_frames=mask,
            radius=radius,
            color=color,
            name=f'{name} {hand_name}',
            material=Material(color=color, ambient=0.35),
            cast_shadow=False,
            is_selectable=False,
        ))
    return nodes
