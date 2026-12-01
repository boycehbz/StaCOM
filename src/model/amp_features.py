"""Twelve-frame motion prior, independent of task contact targets.

Geometry comes from SMPL-X, never the auxiliary prediction channels. Root and
shape are observed but detached from AMP; existing root planning remains in
charge. All world vectors use Y-up, and horizontal heading is removed.
"""
import math
from contextlib import contextmanager
from collections import OrderedDict

import torch
from torch import nn
import torch.nn.functional as F
from utils.rotation_conversions import matrix_to_rotation_6d, matrix_to_axis_angle
from mix.motion.gait.locomotion import world_points

FORMAT = 'temporal_amp_12_v1'
KEY_JOINTS = (4, 5, 7, 8, 10, 11, 20, 21)
BLOCKS = OrderedDict(pose=126, angular_velocity=63, key_position=24,
    key_relative_velocity=24, key_world_velocity=24, foot_height=6,
    foot_world_velocity=18, support=6, root=13, torso=3)
SLICES = {}
cursor = 0
for name, size in BLOCKS.items():
    SLICES[name] = slice(cursor, cursor+size)
    cursor += size
FEATURE_DIM = cursor


def difference(x, fps):
    """Backward derivative; frame zero uses the first forward difference."""
    if x.shape[1] < 2:
        return torch.zeros_like(x)
    d = (x[:, 1:]-x[:, :-1])*fps
    return torch.cat((d[:, :1], d), 1)


def heading_frame(rotation):
    forward = rotation[..., :, 2]
    # Blend-free vertical fallback avoids normalizing a vanishing projection.
    horizontal = torch.stack((forward[..., 0], torch.zeros_like(forward[..., 1]), forward[..., 2]), -1)
    fallback = torch.stack((-rotation[..., 2, 0], torch.zeros_like(forward[..., 1]), rotation[..., 0, 0]), -1)
    horizontal = torch.where(horizontal.norm(dim=-1, keepdim=True)>.05, horizontal, fallback)
    z = F.normalize(horizontal, dim=-1)
    y = torch.zeros_like(z); y[..., 1] = 1
    x = torch.cross(y, z, dim=-1)
    return torch.stack((x, y, z), -1)


def angular_velocity(rotations, fps):
    if rotations.shape[1] < 2:
        return rotations.new_zeros(*rotations.shape[:-2], 3)
    delta = rotations[:, :-1].transpose(-1, -2)@rotations[:, 1:]
    v = matrix_to_axis_angle(delta)*fps
    return torch.cat((v[:, :1], v), 1)


def features(rotations, native, data, fps=30.):
    """[B,T,307], derived identically for cached real and generated motion."""
    points = world_points(native, data)
    frame_rotation = data.get('motion_frame', data['obj_pose'])[..., :3, :3]
    root_rotation = frame_rotation@rotations[:, :, 0]
    heading = heading_frame(root_rotation)
    def local(v):
        return torch.einsum('btji,bt...j->bt...i', heading, v)
    root = points[:, :, 0]
    keys = points[:, :, KEY_JOINTS]
    relative = local(keys-root[:, :, None])
    foot = points[:, :, 60:66]
    foot_velocity = local(difference(foot, fps))
    floor = torch.as_tensor(data.get('ground_height', 0.), device=root.device, dtype=root.dtype)
    if floor.ndim == 1:
        floor = floor[:, None]
    floor = torch.broadcast_to(floor, root.shape[:2])
    foot_height = foot[..., 1]-floor[..., None]
    # Geometric support is smooth and differentiable: the planner cannot win
    # by changing a support probability while keeping a sliding foot.
    horizontal_speed = foot_velocity[..., [0, 2]].square().sum(-1).add(1e-8).sqrt()
    support = torch.sigmoid((.04-foot_height)/.015)*torch.exp(-horizontal_speed/.15)
    root_features = torch.cat(((root[..., 1]-floor)[..., None],
        matrix_to_rotation_6d(heading.transpose(-1, -2)@root_rotation),
        local(difference(root, fps)), angular_velocity(root_rotation, fps)), -1)
    blocks = dict(pose=matrix_to_rotation_6d(rotations[:, :, 1:22]).flatten(-2),
        angular_velocity=angular_velocity(rotations[:, :, 1:22], fps).flatten(-2),
        key_position=relative.flatten(-2),
        key_relative_velocity=local(difference(keys-root[:, :, None], fps)).flatten(-2),
        key_world_velocity=local(difference(keys, fps)).flatten(-2),
        foot_height=foot_height, foot_world_velocity=foot_velocity.flatten(-2), support=support,
        root=root_features, torso=local(F.normalize(points[:, :, 12]-root, dim=-1)))
    value = torch.cat([blocks[name] for name in BLOCKS], -1)
    assert value.shape[-1] == FEATURE_DIM
    return value


def real_features(model, data):
    """No GT SMPL decode: all coordinates are the existing immutable cache."""
    from utils.rotation_conversions import axis_angle_to_matrix
    with torch.no_grad():
        rotation = axis_angle_to_matrix(data['pose'].squeeze(2).reshape(*data['frame_valid'].shape, 52, 3))
        return features(rotation, data['native_joints'], data, model.motion_fps)


def generated_features(model, x, data, return_geometry=False):
    from utils.body import native_from_motion
    scope = x.new_zeros(x.shape[-1]); scope[6:132] = 1
    if getattr(model, 'walk_revised_enabled', False):
        from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
        scope.zero_()
        for j in LEG_ROTATIONS:
            scope[6*j:6*(j+1)] = 1
    scoped = x.detach()+(x-x.detach())*scope
    native = native_from_motion(model, scoped, vertices=False)[1]
    rotations = model.rotations(scoped)
    value = features(rotations, native, data, model.motion_fps)
    return (value, rotations, native) if return_geometry else value


def clip_indices(real, frame_valid, length=12, per_sequence=8):
    """Balance active/quiet real clips without forcing standing clips to walk."""
    indices = []
    for b in range(len(real)):
        starts = torch.arange(1, real.shape[1]-length+1, device=real.device)
        if not len(starts):
            continue
        time = starts[:, None]+torch.arange(length, device=real.device)
        valid = (frame_valid[b, time]>.5).all(-1)&(frame_valid[b, starts-1]>.5)
        starts, time = starts[valid], time[valid]
        if not len(starts):
            continue
        root_speed = real[b, time, SLICES['root']][..., 7:10].norm(dim=-1).mean(-1)
        foot_speed = real[b, time, SLICES['key_relative_velocity']][..., :18].reshape(len(time),length,6,3).norm(dim=-1).mean((-1,-2))
        active = (root_speed>.08)|(foot_speed>.12)
        picks = []
        for mask in (active, ~active):
            group = starts[mask]
            if len(group):
                count = min(len(group), per_sequence//2 if active.any() and (~active).any() else per_sequence)
                picks.append(group[torch.randperm(len(group), device=real.device)[:count]])
        chosen = torch.cat(picks)
        indices.extend((b, int(start)) for start in chosen)
    return indices


def clips(value, indices, length):
    if not indices:
        return value.new_empty(0, length, FEATURE_DIM)
    b = torch.tensor([i[0] for i in indices], device=value.device)
    t = torch.tensor([i[1] for i in indices], device=value.device)[:, None]+torch.arange(length,device=value.device)
    return value[b[:, None], t]


class MotionDiscriminator(nn.Module):
    def __init__(self, length, mean, std):
        super().__init__()
        self.length = length
        self.register_buffer('feature_mean', mean.clone())
        self.register_buffer('feature_std', std.clone())
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))
        self.frame = nn.Sequential(nn.Linear(FEATURE_DIM,128),nn.LeakyReLU(.2),
                                   nn.Linear(128,128),nn.LeakyReLU(.2))
        self.pose_head = nn.Linear(128,1)
        self.temporal = nn.Sequential(nn.Conv1d(128,128,3,padding=1),nn.LeakyReLU(.2),
            nn.Conv1d(128,128,3,padding=2,dilation=2),nn.LeakyReLU(.2),nn.Flatten(),
            nn.Linear(128*length,128),nn.LeakyReLU(.2),nn.Linear(128,1))

    def forward(self, value):
        normalized = 10*torch.tanh((value-self.feature_mean)/self.feature_std/10)
        frame = self.frame(normalized)
        return torch.cat((self.pose_head(frame).mean(1),self.temporal(frame.transpose(1,2))),-1)


@contextmanager
def frozen(module):
    flags = [p.requires_grad for p in module.parameters()]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(module.parameters(),flags):
            p.requires_grad_(flag)


class TemporalAMP:
    def __init__(self, config, device, mean, std):
        self.config = config
        self.length = int(config.amp_revised_clip_frames)
        self.discriminator = MotionDiscriminator(self.length,mean,std).to(device)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(),lr=config.amp_revised_lr,betas=(.5,.999))
        self.last_metrics = {}
        self.head_weights = torch.tensor([.25,.75],device=device)

    def weight(self, epoch):
        return self.config.amp_revised_weight*min(1.,max(0.,(epoch+1)/self.config.amp_revised_ramp_epochs))

    def prepare(self, model, x, data):
        from utils.rotation_conversions import axis_angle_to_matrix
        reference = real_features(model,data)
        fake, fake_rotations, fake_native = generated_features(model,x,data,return_geometry=True)
        # Retarget recorded body motion onto the SAME detached root trajectory.
        # Positives and negatives cannot be distinguished by root drift/tilt,
        # and AMP cannot bend the legs merely to compensate a bad root height.
        with torch.no_grad():
            rotations = axis_angle_to_matrix(data['pose'].squeeze(2).reshape(*data['frame_valid'].shape,52,3))
            target = data['native_joints']
            delta = fake_rotations[:,:,0].detach()@rotations[:,:,0].transpose(-1,-2)
            native = torch.einsum('btij,btnj->btni',delta,target-target[:,:,:1])+fake_native[:,:,:1].detach()
            rotations[:,:,0] = fake_rotations[:,:,0].detach()
            real = features(rotations,native,data,model.motion_fps)
        ids = clip_indices(reference,data['frame_valid'],self.length,self.config.amp_revised_clips_per_sequence)
        return clips(real,ids,self.length),clips(fake,ids,self.length),ids

    def matched_context(self, real, fake):
        # The discriminator sees identical root-only context in each pair.
        # It must evaluate how body/feet coordinate with that context, rather
        # than classify the pair from an uncorrectable root feature alone.
        r = real.clone()
        r[..., SLICES['root']] = fake[..., SLICES['root']].detach()
        return r

    def discriminator_step(self, real, fake):
        if not len(real):
            return {}
        d = self.discriminator
        self.optimizer.zero_grad(set_to_none=True)
        real = self.matched_context(real.detach(),fake.detach())
        apply_r1 = int(d.updates)%self.config.amp_revised_r1_interval == 0
        real.requires_grad_(apply_r1)
        real_logits, fake_logits = d(real),d(fake.detach())
        base = (F.softplus(-real_logits).mean(0)+F.softplus(fake_logits).mean(0))@self.head_weights
        r1 = base.new_zeros(())
        if apply_r1:
            gradient = torch.autograd.grad((real_logits*self.head_weights).sum(),real,create_graph=True)[0]
            # Measure in normalized feature units, not mixed metres/radians.
            r1 = (gradient*d.feature_std).square().sum((1,2)).mean()
            base = base + .5*self.config.amp_revised_r1_weight*self.config.amp_revised_r1_interval*r1
        base.backward()
        norm = torch.nn.utils.clip_grad_norm_(d.parameters(),10.,error_if_nonfinite=True)
        self.optimizer.step();d.updates.add_(1)
        self.last_metrics = dict(discriminator_loss=float(base.detach()),real_score=float(real_logits.mean().detach()),
            fake_score=float(fake_logits.mean().detach()),real_accuracy=float((real_logits>0).float().mean()),
            fake_accuracy=float((fake_logits<0).float().mean()),r1=float(r1.detach()),
            discriminator_gradient=float(norm),clips=len(real))
        return self.last_metrics

    def generator_loss(self, fake, epoch):
        if not len(fake):
            return fake.sum()*0
        with frozen(self.discriminator):
            logits = self.discriminator(fake)
        return (F.softplus(-logits).mean(0)@self.head_weights)*self.weight(epoch)
