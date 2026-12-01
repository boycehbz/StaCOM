from contextlib import nullcontext

import torch

from torch import nn

from torch.nn import functional as F

from model.contact_points import FixedContactModel

def real_frames(data):
    pose = data['obj_pose']
    mask = data.get('frame_valid', torch.ones(pose.shape[:2], device=pose.device)) > .5
    if mask.ndim != 2 or mask.shape != pose.shape[:2]:
        raise ValueError('Expected frame_valid (B,T)')
    # Base fixed point decoder uses frame 0; reject empty/interior-gap sequences.
    if not mask[:, 0].all() or ((~mask[:, :-1]) & mask[:, 1:]).any():
        raise ValueError('Expected nonempty real-frame prefix and right padding')
    return mask

def motion_features(pose, mask, fps):
    """17D: local velocity3, acceleration3, rotation delta9, time2.

    World=R@local+t, hence local derivatives=R^T@world derivatives.
    Rotation delta=(R[t-1]^T@R[t]-I)*fps, avoiding Euler-angle wrap.
    Missing derivatives at the beginning are zero. No derivatives across padding.
    """
    rotation, translation = pose[..., :3, :3], pose[..., :3, 3]
    velocity, acceleration = torch.zeros_like(translation), torch.zeros_like(translation)
    angular = pose.new_zeros((*pose.shape[:2], 9))
    pair = mask[:, 1:] & mask[:, :-1]
    velocity[:, 1:] = (translation[:, 1:] - translation[:, :-1]) * fps * pair[..., None]
    acceleration[:, 2:] = (velocity[:, 2:] - velocity[:, 1:-1]) * fps * (
        pair[:, 1:] & pair[:, :-1])[..., None]
    relative = rotation[:, :-1].transpose(-1, -2) @ rotation[:, 1:]
    angular[:, 1:] = ((relative - torch.eye(3, device=pose.device, dtype=pose.dtype))
                      * fps).flatten(-2) * pair[..., None]
    velocity = torch.einsum('btji,btj->bti', rotation, velocity)
    acceleration = torch.einsum('btji,btj->bti', rotation, acceleration)
    index = torch.arange(pose.shape[1], device=pose.device, dtype=pose.dtype)[None].expand(mask.shape)
    fraction = index / (mask.sum(1, keepdim=True) - 1).clamp(min=1)
    result = torch.cat([torch.asinh(velocity), torch.asinh(acceleration), torch.asinh(angular),
                        fraction[..., None], (index / fps)[..., None]], -1)
    return result.masked_fill(~mask[..., None], 0)

class TemporalValidHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.convs = nn.ModuleList(nn.Conv1d(hidden_dim, hidden_dim, 3, padding=d, dilation=d)
                                   for d in (1, 2, 4))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_dim) for _ in self.convs)
        self.output = nn.Linear(hidden_dim, 1)
        # Exact baseline initialization; train output first, then inner layers.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, mask):
        b, t, h, _ = features.shape
        keep = mask[:, None, :, None].expand(-1, h, -1, -1).reshape(b*h, t, 1)
        # Reorder BEFORE the nonlinear projection. In this CPU environment,
        # permuting its output caused erroneous strided GELU backward gradients.
        x = features.permute(0, 2, 1, 3).reshape(b*h, t, -1).contiguous()
        x = self.input(x).masked_fill(~keep, 0)
        for conv, norm in zip(self.convs, self.norms):
            conv_input = x.transpose(1, 2).contiguous()
            temporal = conv(conv_input)
            temporal = temporal.transpose(1, 2).contiguous()
            x = (x + F.gelu(norm(temporal))).masked_fill(~keep, 0)
        return self.output(x).reshape(b, h, t).transpose(1, 2).unsqueeze(2)

class FixedTemporalValidModel(nn.Module):
    def __init__(self, base=None, hidden_dim=128, fps=30.0, freeze_base=True,
                 isolate_valid_gradients=True):
        super().__init__()
        if fps <= 0:
            raise ValueError('fps must be positive')
        self.base = FixedContactModel() if base is None else base
        self.freeze_base = freeze_base
        self.isolate_valid_gradients = isolate_valid_gradients
        self.base.requires_grad_(not freeze_base)
        if freeze_base:
            self.base.eval()
        self.config = {'hidden_dim': hidden_dim, 'fps': fps, 'freeze_base': freeze_base,
                       'isolate_valid_gradients': isolate_valid_gradients}
        self.fps = fps
        # Default: frame256 + hand256 + local xyz/normal6 + motion/time17 + hand ID2 = 537.
        self.feature_dim = self.base.valid_head.in_features + 6 + 17 + self.base.num_hands
        self.valid_branch = TemporalValidHead(self.feature_dim, hidden_dim)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_base:
            self.base.eval()
        return self

    def extract(self, data):
        with torch.no_grad() if self.freeze_base else nullcontext():
            return self._extract(data)

    def _extract(self, data):
        mask = real_frames(data)
        output = self.base(data, return_valid_features=True,
                           detach_valid_inputs=self.isolate_valid_gradients)
        frame, hand = output.pop('valid_frame_features'), output.pop('valid_hand_features')
        geometry = torch.cat([output['fixed_local_point'], output.pop('fixed_local_normal')], -1)
        b, t, _ = frame.shape
        h = hand.shape[1]
        identity = torch.eye(h, device=frame.device, dtype=frame.dtype)[None, None].expand(b,t,-1,-1)
        features = torch.cat([frame[:, :, None].expand(-1,-1,h,-1),
            hand[:, None].expand(-1,t,-1,-1), geometry[:, None].expand(-1,t,-1,-1),
            motion_features(data['obj_pose'], mask, self.fps)[:, :, None].expand(-1,-1,h,-1), identity], -1)
        return output, features.masked_fill(~mask[:, :, None, None], 0), mask

    def predict_logits(self, features, base_logits, mask):
        if self.freeze_base or self.isolate_valid_gradients:
            features = features.detach()
        if self.freeze_base:
            base_logits = base_logits.detach()
        logits = base_logits + self.valid_branch(features, mask)
        return logits.masked_fill(~mask[:, :, None, None], -30.)

    def forward(self, data):
        output, features, mask = self.extract(data)
        logits = self.predict_logits(features, output['pred_contact_logits'], mask)
        output['pred_contact_logits'] = logits
        output['pred_contact_valid'] = logits.sigmoid().masked_fill(~mask[:, :, None, None], 0)
        return output
