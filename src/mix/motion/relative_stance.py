"""Learn horizontal root corrections in each actor's own stance frame."""
import torch
from torch import nn
from torch.nn import functional as F


def stance_features(root, data):
    pose = data['obj_pose']
    centre = pose[..., :3, 3]
    valid = data['frame_valid'].bool()
    hands = data['contact_valid'].reshape(*valid.shape, 2).bool() & valid[..., None]
    local = data['contact_points'].reshape(*valid.shape, 2, 3)
    frame = data['motion_frame']
    points = torch.einsum('btij,bthj->bthi', frame[..., :3, :3], local) + frame[..., None, :3, 3]
    on_mesh = torch.einsum('btji,bthj->bthi', pose[..., :3, :3], points - centre[..., None, :])
    anchor = (on_mesh * hands[..., None]).sum((1, 2)) / hands.sum((1, 2)).clamp_min(1)[:, None]
    grasp = torch.einsum('btij,bj->bti', pose[..., :3, :3], anchor)
    relative = root - centre
    # A fixed horizontal basis per actor avoids flips as the predicted root crosses
    # the centre. The predicted grasp identifies the role even before approaching.
    avg = (grasp[..., [0, 2]] * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
    fallback = relative[:, 0, [0, 2]]
    axis = torch.where(avg.norm(dim=-1, keepdim=True) > .08, avg, fallback)
    axis = torch.where(axis.norm(dim=-1, keepdim=True) > .001, axis, axis.new_tensor([1., 0.]))
    axis = F.normalize(axis, dim=-1)
    basis = torch.stack((axis, torch.stack((-axis[:, 1], axis[:, 0]), -1)), -1)
    def planar(v):
        return torch.einsum('bti,bij->btj', v[..., [0, 2]], basis)
    clock = torch.arange(root.shape[1], device=root.device)[None].expand_as(valid)
    last = (valid.sum(1, keepdim=True) - 1).clamp_min(0)
    now = clock.clamp(max=last)
    previous = (now - 5).clamp_min(0)
    future = torch.minimum(now + 5, last)
    batch = torch.arange(len(root), device=root.device)[:, None]
    velocity = (centre[batch, future] - centre[batch, previous]) * (15 / (future - previous).clamp_min(1))[..., None]
    active = hands.any(-1)
    before = ~active.cumsum(1).bool()
    after = ~active.flip(1).cumsum(1).flip(1).bool()
    features = torch.cat([planar(relative), relative[..., 1:2], planar(grasp), grasp[..., 1:2],
                          planar(velocity), velocity[..., 1:2], planar(centre - centre[:, :1]),
                          (centre[..., 1] - data['ground_height'].reshape(len(root), -1)[:, :1])[..., None],
                          hands.float(), before[..., None], after[..., None],
                          (now / last.clamp_min(1))[..., None]], -1)
    return features, basis


class RelativeStance(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 64),
                                    nn.SiLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, basis):
        local = .22 * torch.tanh(self.layers(features))
        horizontal = torch.einsum('btj,bij->bti', local, basis)
        return torch.stack((horizontal[..., 0], torch.zeros_like(horizontal[..., 0]), horizontal[..., 1]), -1)


def training_loss(model, state, data):
    """Fit the same displacement teacher as the probe on the current training rollout."""
    from mix.motion.checkpoint_io import inference
    from mix.motion.directional_stance import directional_target

    cond = inference(data)
    world = state['world'].detach()
    goals, _ = directional_target(model, world, data, cond, state['volume_radii_v53'], model.mix_actor)
    features, basis = stance_features(world[:, :, 0], cond)
    correction = model.relative_stance(features, basis)
    # OMOMO has one observed actor. The training view duplicates that actor
    # for the legacy pair losses. Only its selected row contributes here.
    valid = cond['frame_valid'].bool()
    if model.mix_actor is not None:
        valid = valid.clone()
        valid[1 - model.mix_actor] = False
    pred = torch.einsum('bti,bij->btj', correction[..., [0, 2]], basis)
    target = torch.einsum('bti,bij->btj', goals[..., [0, 2]], basis)
    error = F.smooth_l1_loss(pred / .06, target / .06, reduction='none').mean(-1)
    weight = valid * torch.where(target.norm(dim=-1) > .05, 2., 1.)
    return (error * weight).sum() / weight.sum().clamp_min(1)
