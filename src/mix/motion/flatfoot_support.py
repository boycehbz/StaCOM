import numpy as np

import torch

from torch.nn import functional as F

from utils.body import HandSMPLXModel

from utils.hand_geometry import SparseHandDecoder

from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d

VERSION = 'core_support_flatfoot_data_v45'

FOOT_JOINTS = (7, 8, 10, 11)

JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)

def support_weights(stance, radius=4):
    """One continuous ramp inside each support; do not cross a swing gap."""
    from mix.motion.pair.sparse_labels import intervals
    weight = np.zeros_like(stance, dtype=np.float32)
    for actor in range(len(stance)):
        for foot in (0, 1):
            for start, end in intervals(stance[actor, :, foot] > .5):
                x = np.arange(end-start, dtype=np.float32)
                left = x/radius if start > 0 else np.ones_like(x)
                right = (end-start-1-x)/radius if end < stance.shape[1] else np.ones_like(x)
                u = np.clip(np.minimum(left, right), 0, 1)
                weight[actor, start:end, foot] = u*u*(3-2*u)
    return weight

def foot_frame(markers):
    heel = markers[..., 2, :]
    forward = F.normalize(markers[..., :2, :].mean(-2)-heel, dim=-1, eps=1e-7)
    normal = F.normalize(torch.cross(markers[..., 0, :]-heel, markers[..., 1, :]-heel, dim=-1), dim=-1, eps=1e-7)
    normal = normal*torch.where(normal[..., 1:2] < 0, -1., 1.)
    right = F.normalize(torch.cross(normal, forward, dim=-1), dim=-1, eps=1e-7)
    normal = torch.cross(forward, right, dim=-1)
    return torch.stack((right, normal, forward), -1)

def flat_delta(markers):
    frame = foot_frame(markers)
    forward = frame[..., :, 2].clone(); forward[..., 1] = 0
    forward = F.normalize(forward, dim=-1, eps=1e-7)
    up = torch.zeros_like(forward); up[..., 1] = 1
    right = torch.cross(up, forward, dim=-1)
    return torch.stack((right, up, forward), -1)@frame.transpose(-1, -2)

class FootRepair:
    def __init__(self, device='cuda:0'):
        self.device = device
        self.body = HandSMPLXModel(device).eval()
        self.body.requires_grad_(False)
        body = self.body.model
        dominant = body.lbs_weights.argmax(-1)
        self.feet = [((dominant == a)|(dominant == t)).nonzero().flatten() for a, t in ((7, 10), (8, 11))]
        self.marker_ids = body.vertex_joint_selector.extra_joints_idxs[5:11]
        self.hand_ids = ((body.lbs_weights[:, 20]+body.lbs_weights[:, 21]+body.lbs_weights[:, 25:].sum(-1)) > .2).nonzero().flatten()
        decoder = SparseHandDecoder(body).to(device)
        ids = torch.unique(torch.cat((*self.feet, self.marker_ids)))
        decoder.ids = ids; decoder.template = body.v_template[ids]
        decoder.dirs = torch.cat((body.shapedirs, body.expr_dirs), -1)[ids]
        decoder.pose_dirs = body.posedirs.reshape(body.posedirs.shape[0], -1, 3)[:, ids].flatten(1)
        decoder.weights = body.lbs_weights[ids]
        lookup = torch.full((len(body.v_template),), -1, device=device, dtype=torch.long)
        lookup[ids] = torch.arange(len(ids), device=device)
        self.marker_lookup = lookup[self.marker_ids]
        self.sole_lookup = [lookup[v] for v in self.feet]
        self.decoder = decoder.requires_grad_(False)
        self.parents = body.parents[:22].tolist()

    def globals(self, rotation, frame):
        values = []
        for j in range(22):
            values.append(frame[..., :3, :3]@rotation[..., j, :, :] if j == 0 else values[self.parents[j]]@rotation[..., j, :, :])
        return values

    def geometry(self, rotation, beta, trans, frame):
        motion = torch.cat((matrix_to_rotation_6d(rotation).flatten(-2), beta, trans), -1)
        vertices, native = self.decoder(self.body, motion)
        world = torch.einsum('btij,btvj->btvi', frame[..., :3, :3], vertices)+frame[..., None, :3, 3]
        markers = world[:, :, self.marker_lookup].reshape(*beta.shape[:2], 2, 3, 3)
        sole = torch.stack([world[:, :, ids, 1].amin(-1) for ids in self.sole_lookup], -1)
        return markers, sole, native

    @torch.no_grad()
    def repair(self, pose, beta, trans, frame, weights, chunk=48):
        """Arrays B,T,D; return edited local AA with every other channel exact."""
        out = pose.copy()
        for start in range(0, pose.shape[1], chunk):
            end = min(start+chunk, pose.shape[1])
            def tensor(x):
                return torch.as_tensor(x[:, start:end], device=self.device, dtype=torch.float32)
            original = axis_angle_to_matrix(tensor(pose).reshape(pose.shape[0], end-start, 52, 3))
            rotations = original.clone()
            b, t, f, w = tensor(beta), tensor(trans), tensor(frame), tensor(weights)
            _, original_sole, _ = self.geometry(original, b, t, f)
            # Neutral forefoot articulation removes a second independently
            # bent toe segment; ankle is solved from actual surface geometry.
            rotations[:, :, [10, 11]] = torch.eye(3, device=self.device)
            for _ in range(5):
                markers, _, _ = self.geometry(rotations, b, t, f)
                delta = flat_delta(markers)
                glob = self.globals(rotations, f)
                for side in (0, 1):
                    ankle = 7+side
                    rotations[:, :, ankle] = glob[4+side].transpose(-1, -2)@delta[:, :, side]@glob[ankle]
            selected = list(FOOT_JOINTS)
            change = matrix_to_axis_angle(original[:, :, selected].transpose(-1, -2)@rotations[:, :, selected])
            amount = w[:, :, [0, 1, 0, 1], None]
            blended = original[:, :, selected]@axis_angle_to_matrix(change*amount)
            rotations[:, :, selected] = blended
            # Restore the old foot-surface height, not an invented trajectory.
            # Root/torso stay exactly fixed. The analytic IK transports the old
            # bend plane, and clamps unreachable targets rather than stretching.
            from mix.motion.gait.plan_gt_teacher import between, two_bone
            for _ in range(3):
                _, sole, native = self.geometry(rotations, b, t, f)
                world = torch.einsum('btij,btvj->btvi', f[..., :3, :3], native)+f[..., None, :3, 3]
                glob = self.globals(rotations, f)
                for side in (0, 1):
                    hip, knee, ankle = 1+side, 4+side, 7+side
                    goal = world[:, :, ankle].clone()
                    dy = (original_sole[:, :, side]-sole[:, :, side]).clamp(-.08, .08)
                    goal[..., 1] += torch.where(w[:, :, side] > 0, dy, 0.)
                    nk, na, _ = two_bone(world[:, :, hip], world[:, :, knee], world[:, :, ankle], goal)
                    gh = between(world[:, :, knee]-world[:, :, hip], nk-world[:, :, hip])@glob[hip]
                    gk = between(world[:, :, ankle]-world[:, :, knee], na-nk)@glob[knee]
                    mask = (w[:, :, side] > 0)[..., None, None]
                    rotations[:, :, hip] = torch.where(mask, glob[0].transpose(-1, -2)@gh, rotations[:, :, hip])
                    rotations[:, :, knee] = torch.where(mask, gh.transpose(-1, -2)@gk, rotations[:, :, knee])
                    rotations[:, :, ankle] = torch.where(mask, gk.transpose(-1, -2)@glob[ankle], rotations[:, :, ankle])
            aa = matrix_to_axis_angle(rotations[:, :, list(JOINTS)]).cpu().numpy()
            view = out[:, start:end].reshape(pose.shape[0], end-start, 52, 3)
            for i, joint in enumerate(JOINTS):
                mask = weights[:, start:end, i % 2] > 0
                view[:, :, joint] = np.where(mask[..., None], aa[:, :, i], view[:, :, joint])
        return out

    @torch.no_grad()
    def decode(self, pose, beta, trans, frame, ground, chunk=32):
        native, auxiliary, sole, markers = [], [], [], []
        for start in range(0, pose.shape[1], chunk):
            end = min(start+chunk, pose.shape[1]); b, n = pose.shape[0], end-start
            args = [torch.as_tensor(v[:, start:end], device=self.device, dtype=torch.float32).reshape(b*n, -1) for v in (beta, pose, trans)]
            result = self.body.output(*args)
            native.append(result.joints.reshape(b, n, -1, 3).cpu().numpy())
            auxiliary.append(self.body.auxiliary_joints(result).reshape(b, n, -1, 3).cpu().numpy())
            f = torch.as_tensor(frame[:, start:end], device=self.device, dtype=torch.float32)
            vv = result.vertices.reshape(b, n, -1, 3)
            vv = torch.einsum('btij,btvj->btvi', f[..., :3, :3], vv)+f[..., None, :3, 3]
            sole.append(torch.stack([vv[:, :, ids, 1].amin(-1) for ids in self.feet], -1).cpu().numpy()-np.asarray(ground).reshape(b, 1, 1))
            markers.append(vv[:, :, self.marker_ids].reshape(b, n, 2, 3, 3).cpu().numpy())
        return dict(native_joints=np.concatenate(native, 1), joints=np.concatenate(auxiliary, 1),
                    gt_sole_height=np.concatenate(sole, 1), foot_markers=np.concatenate(markers, 1))

def metrics(markers, sole, weight):
    forward = markers[..., :2, :].mean(-2)-markers[..., 2, :]
    side = markers[..., 0, :]-markers[..., 1, :]
    pitch = np.degrees(np.arctan2(forward[..., 1], np.linalg.norm(forward[..., [0, 2]], axis=-1)))
    roll = np.degrees(np.arctan2(side[..., 1], np.linalg.norm(side[..., [0, 2]], axis=-1)))
    rows = []
    for actor in range(len(markers)):
        for foot in (0, 1):
            mask = weight[actor, :, foot] >= .999
            row = dict(actor=actor, foot=foot, fully_flat_frames=int(mask.sum()),
                penetration_max_cm=float(np.maximum(-sole[actor, :, foot], 0).max()*100))
            for name, values in (('pitch', pitch), ('roll', roll)):
                v = np.abs(values[actor, mask, foot])
                row[name+'_abs_mean_deg'] = float(v.mean()) if len(v) else None
                row[name+'_abs_p95_deg'] = float(np.quantile(v, .95)) if len(v) else None
                row[name+'_abs_max_deg'] = float(v.max()) if len(v) else None
            rows.append(row)
    return rows
