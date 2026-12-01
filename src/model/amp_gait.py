import torch

from torch import nn

import torch.nn.functional as F

from model.amp_features import (
    TemporalAMP, MotionDiscriminator, features, real_features, clips, SLICES)

from mix.motion.objectives.association_amp import attenuate_legs

from utils.body import native_from_motion

from utils.rotation_conversions import matrix_to_rotation_6d

class MultiScaleDiscriminator(nn.Module):
    def __init__(self, mean, std, length=48):
        super().__init__()
        assert length % 12 == 0
        self.length = length
        self.short = MotionDiscriminator(12, mean, std)
        self.long = MotionDiscriminator(length, mean, std)

    @property
    def feature_mean(self):
        return self.long.feature_mean

    @property
    def feature_std(self):
        return self.long.feature_std

    @property
    def updates(self):
        return self.long.updates

    def forward(self, value):
        short = self.short(value.reshape(-1, 12, value.shape[-1]))
        short = short.reshape(len(value), self.length//12, 2).mean(1)
        long = self.long(value)[:, 1:2]
        return torch.cat((short, long), -1)

def corrupt_motion(model, motion, kind, anchor=None, factor=.15):
    """Change local rotations, then decode once; never splice feature blocks."""
    shrunk = attenuate_legs(model, motion, factor, anchor)
    if kind == 'glide':
        return shrunk
    altered = motion.clone()
    if kind in ('left_only', 'right_only'):
        # Name identifies the side that still moves.
        frozen = (2, 5, 8, 11) if kind == 'left_only' else (1, 4, 7, 10)
        for j in frozen:
            altered[..., 6*j:6*(j+1)] = shrunk[..., 6*j:6*(j+1)]
    elif kind == 'synchronous':
        rotation = model.rotations(motion)
        reflection = torch.diag(motion.new_tensor((-1., 1., 1.)))
        for left, right in ((1, 2), (4, 5), (7, 8), (10, 11)):
            mirrored = reflection@rotation[:, :, left]@reflection
            altered[..., 6*right:6*(right+1)] = matrix_to_rotation_6d(mirrored)
    elif kind in ('ankle_phase', 'reverse_legs', 'chatter'):
        from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
        from utils.rotation_conversions import axis_angle_to_matrix
        rotation = model.rotations(motion)
        if kind == 'ankle_phase':
            ids=(torch.arange(motion.shape[1],device=motion.device)+8).clamp(max=motion.shape[1]-1)
            for j in (7,8,10,11):
                altered[...,6*j:6*(j+1)]=matrix_to_rotation_6d(rotation[:,ids,j])
        elif kind == 'reverse_legs':
            for j in LEG_ROTATIONS:
                altered[...,6*j:6*(j+1)]=matrix_to_rotation_6d(rotation[:,:,j].flip(1))
        else:
            angle=motion.new_zeros(*motion.shape[:2],3)
            angle[...,0]=.10*torch.cos(torch.arange(motion.shape[1],device=motion.device)*torch.pi)
            delta=axis_angle_to_matrix(angle)
            for j in LEG_ROTATIONS:
                altered[...,6*j:6*(j+1)]=matrix_to_rotation_6d(delta@rotation[:,:,j])
    else:
        raise ValueError(kind)
    return altered

@torch.no_grad()
def counter_pairs(model, data, ids, length, kind):
    gt = model._encode_motion(data)
    anchor = torch.multinomial(data['frame_valid'].to(gt), 1).squeeze(-1)
    altered = corrupt_motion(model, gt, kind, anchor, factor=0. if kind != 'glide' else .15)
    native = native_from_motion(model, altered, vertices=False)[1]
    real = clips(real_features(model, data), ids, length)
    negative = clips(features(model.rotations(altered), native, data, model.motion_fps), ids, length)
    negative[..., SLICES['root']] = real[..., SLICES['root']]
    speed = real[..., SLICES['root']][..., [7, 9]].norm(dim=-1).mean(-1)
    leg_speed = real[..., SLICES['key_relative_velocity']][..., :18].reshape(-1,length,6,3).norm(dim=-1).mean((1,2))
    active = (speed > .08) & (leg_speed > .08)
    return real[active], negative[active]

class WalkAMP(TemporalAMP):
    KINDS = ('glide', 'left_only', 'right_only', 'synchronous')

    def __init__(self, config, device, mean, std):
        super().__init__(config, device, mean, std)
        self.length = config.walk_amp_long_frames
        self.discriminator = MultiScaleDiscriminator(mean, std, self.length).to(device)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=config.amp_revised_lr, betas=(.5,.999))
        self.head_weights = torch.tensor((.15, .25, .60), device=device)
        self.pending = []
        if getattr(config, 'joint_gait_enabled', False):
            self.KINDS = self.KINDS + ('ankle_phase', 'reverse_legs', 'chatter')

    def weight(self, epoch):
        # A new temporal discriminator is fresh even when the generator is
        # warm-started at epoch10. Its ramp starts at the NEW training boundary.
        origin=int(getattr(self.config,'gait_amp_epoch_origin',0))
        return super().weight(epoch-origin)

    def prepare(self, model, x, data):
        real, fake, ids = super().prepare(model, x, data)
        if ids:
            kind = self.KINDS[int(self.discriminator.updates) % len(self.KINDS)]
            positive, negative = counter_pairs(model, data, ids, self.length, kind)
            self.pending.append((kind, positive, negative))
        return real, fake, ids

    def discriminator_step(self, real, fake):
        pending, self.pending = self.pending, []
        if not len(real):
            return {}
        d = self.discriminator
        self.optimizer.zero_grad(set_to_none=True)
        real = self.matched_context(real.detach(), fake.detach())
        apply_r1 = int(d.updates) % self.config.amp_revised_r1_interval == 0
        real.requires_grad_(apply_r1)
        p, n = d(real), d(fake.detach())
        objective = (F.softplus(-p).mean(0)+F.softplus(n).mean(0))@self.head_weights
        metrics = {}
        counter = objective.new_zeros(())
        available = [(k,a,b) for k,a,b in pending if len(a)]
        for kind, positive, negative in available:
            pl, nl = d(positive)[:, 1:], d(negative)[:, 1:]
            extra = .5*(F.softplus(nl).mean()+F.softplus(self.config.walk_amp_rank_margin+nl-pl).mean())
            counter = counter + extra/len(available)
            metrics['counter_'+kind+'_pairs'] = metrics.get('counter_'+kind+'_pairs', 0)+len(pl)
            metrics['counter_'+kind+'_rank_accuracy'] = float((pl > nl).float().mean())
        objective = objective+self.config.walk_amp_counter_weight*counter
        r1 = objective.new_zeros(())
        if apply_r1:
            grad = torch.autograd.grad((p*self.head_weights).sum(), real, create_graph=True)[0]
            r1 = (grad*d.feature_std).square().sum((1,2)).mean()
            objective = objective+.5*self.config.amp_revised_r1_weight*self.config.amp_revised_r1_interval*r1
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(d.parameters(), 10., error_if_nonfinite=True)
        self.optimizer.step(); d.updates.add_(1)
        self.last_metrics = dict(discriminator_loss=float(objective.detach()), real_score=float(p.mean().detach()),
            fake_score=float(n.mean().detach()), real_accuracy=float((p>0).float().mean()),
            fake_accuracy=float((n<0).float().mean()), r1=float(r1.detach()), discriminator_gradient=float(norm),
            clips=len(real), counter_loss=float(counter.detach()), **metrics)
        return self.last_metrics
