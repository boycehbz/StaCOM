import torch

from torch import nn

from utils.smplx.lbs import batch_rodrigues, batch_rigid_transform, blend_shapes

class SMPLXJointDecoder(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.refresh(body)

    @torch.no_grad()
    def refresh(self, body):
        triangles = body.faces_tensor[body.lmk_faces_idx]
        extra = body.vertex_joint_selector.extra_joints_idxs
        ids, inverse = torch.unique(torch.cat((extra, triangles.flatten())), sorted=True, return_inverse=True)
        dirs = torch.cat((body.shapedirs, body.expr_dirs), dim=-1)
        values = {
            'joint_template': body.J_regressor @ body.v_template,
            'joint_dirs': torch.einsum('jv,vcl->jcl', body.J_regressor, dirs),
            'vertex_template': body.v_template[ids],
            'vertex_dirs': dirs[ids],
            'pose_dirs': body.posedirs.reshape(body.posedirs.shape[0], -1, 3)[:, ids].flatten(1),
            'weights': body.lbs_weights[ids],
            'extra_indices': inverse[:len(extra)],
            'landmark_indices': inverse[len(extra):].reshape(-1, 3),
        }
        for name, value in values.items():
            if name in self._buffers:
                setattr(self, name, value)
            else:
                self.register_buffer(name, value, persistent=False)

    def forward(self, body, betas, pose, trans):
        n = pose.shape[0]
        # Match the full decoder's subtraction/addition of the hand mean,
        # including its floating point rounding and jaw/eye defaults.
        full_pose = torch.cat((pose[:, :66], body.jaw_pose.expand(n, -1),
            body.leye_pose.expand(n, -1), body.reye_pose.expand(n, -1),
            pose[:, 66:111] - body.left_hand_mean,
            pose[:, 111:156] - body.right_hand_mean), dim=-1) + body.pose_mean
        coefficients = torch.cat((betas, body.expression.expand(n, -1)), dim=-1)
        joints = self.joint_template + blend_shapes(coefficients, self.joint_dirs)
        rotations = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(n, -1, 3, 3)
        native, transforms = batch_rigid_transform(rotations, joints, body.parents, dtype=pose.dtype)
        feature = (rotations[:, 1:] - torch.eye(3, device=pose.device, dtype=pose.dtype)).flatten(1)
        shaped = self.vertex_template + blend_shapes(coefficients, self.vertex_dirs)
        posed = shaped + (feature @ self.pose_dirs).reshape(n, -1, 3)
        skin = (self.weights @ transforms.reshape(n, -1, 16)).reshape(n, -1, 4, 4)
        homogeneous = torch.cat((posed, torch.ones_like(posed[..., :1])), dim=-1)
        vertices = (skin @ homogeneous[..., None])[..., :3, 0]
        extra = vertices[:, self.extra_indices]
        landmarks = torch.einsum('blfi,blf->bli', vertices[:, self.landmark_indices],
                                 body.lmk_bary_coords[None].expand(n, -1, -1))
        return torch.cat((native, extra, landmarks), dim=1) + trans[:, None]
