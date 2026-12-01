import torch

from torch import nn

import torch.nn.functional as F

from model.backbone import NewMotionModel

from utils.body import native_from_motion

def partner(value):
    if len(value) % 2:
        raise ValueError('Double motion requires contiguous [p0,p1] pairs')
    return value.reshape(-1, 2, *value.shape[1:]).flip(1).reshape_as(value)

class PartnerBlock(nn.Module):
    """Reuse the original attention block, enabling its existing partner path."""
    def __init__(self, block):
        super().__init__()
        self.base = block
        self.base.ca_block.requires_grad_(True)
        self.frame_mask = None

    def forward(self, x, y=None, emb=None, key_padding_mask=None,
                obj_features=None, use_cross_attention=True):
        mask = self.frame_mask
        result = self.base(x, y=partner(x), emb=emb,
            key_padding_mask=(mask < .5) if mask is not None else key_padding_mask,
            obj_features=obj_features, use_cross_attention=True)
        return result if mask is None else result * mask[..., None]

class DoubleMotionModel(NewMotionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_agents = 2
        self.blocks = nn.ModuleList([PartnerBlock(block) for block in self.blocks])
        config = kwargs.get('config')
        self.double_relative_weight = float(getattr(config, 'double_relative_weight', 10.))
        self.double_collision_weight = float(getattr(config, 'double_collision_weight', 20.))
        self.posture_loss_names += ('double_relative', 'double_collision')

    def _build_object_condition(self, data):
        # Predicted contacts condition the network; repaired GT remains the loss target.
        if 'conditioning_contact_points' in data:
            condition = dict(data)
            for key in ('points', 'valid', 'normals'):
                condition['contact_' + key] = data['conditioning_contact_' + key]
            return super()._build_object_condition(condition)
        return super()._build_object_condition(data)

    def _predict_velocity(self, x, data, t):
        if len(x) % 2 or not data.get('_paired_people', False):
            raise ValueError('Use the double-person collator/inference adapter')
        frame = data['frame_valid']
        if not torch.equal(frame, partner(frame)):
            raise ValueError('Partners must share the same real-frame mask')
        for block in self.blocks:
            block.frame_mask = frame
        condition = data
        if 'conditioning_contact_points' in data:
            condition = dict(data)
            for key in ('points', 'valid', 'normals'):
                condition['contact_' + key] = data['conditioning_contact_' + key]
        # Gait demand/input_features also reads contacts directly. Pass the
        # predicted view through the whole velocity path, not just its encoder.
        return super()._predict_velocity(x, condition, t)

    def pair_losses(self, native, data):
        """Relative-root supervision and conservative inter-person sphere clearance.

        GT close interactions cap each clearance target, so legitimate touching
        is not pushed apart. This is a joint-sphere proxy, not exact mesh collision.
        Both streams use the same horizontal world origin.
        """
        b, t = native.shape[:2]
        if b % 2:
            raise ValueError('Unpaired geometry')
        truth = data['native_joints'].detach().reshape(b//2, 2, t, -1, 3)
        pred = native.reshape(b//2, 2, t, -1, 3)
        valid = data['frame_valid'].reshape(b//2, 2, t).amin(1)
        relative = F.smooth_l1_loss(pred[:, 0, :, 0]-pred[:, 1, :, 0],
            truth[:, 0, :, 0]-truth[:, 1, :, 0], beta=.05, reduction='none').mean(-1)
        ids = [0, 3, 6, 9, 12, 15, 16, 17, 18, 19, 1, 2, 4, 5, 7, 8]
        radii = native.new_tensor([.12, .13, .14, .14, .10, .10, .08, .08,
                                  .06, .06, .09, .09, .08, .08, .06, .06])
        distance = torch.cdist(pred[:, 0, :, ids, :], pred[:, 1, :, ids, :])
        desired = torch.cdist(truth[:, 0, :, ids, :], truth[:, 1, :, ids, :])
        minimum = torch.minimum(radii[:, None]+radii[None, :], (desired-.01).clamp_min(0))
        collision = (minimum-distance).clamp_min(0).square().mean((-1, -2))
        reduce = lambda v: (v*valid).sum()/valid.sum().clamp_min(1)
        return dict(double_relative_loss=reduce(relative)*self.double_relative_weight,
                    double_collision_loss=reduce(collision)*self.double_collision_weight)

    def forward(self, data):
        result = super().forward(data)
        if self.training:
            native = result.get('pred_native')
            if native is None:
                native = native_from_motion(self, result['pred_x'], vertices=False)[1]
            result.update(self.pair_losses(native, data))
        return result
