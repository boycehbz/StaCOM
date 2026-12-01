import torch

import torch.nn.functional as F

from mix.motion.gait.strict_step_plan import sample

from mix.motion.gait.trajectory_step_plan import yaw_axes

def windows(table, valid):
    """Only an ACTIVE same-side event may terminate a support interval."""
    start, end = table['start'].detach(), table['end'].detach()
    active, side = table['active'].detach() > .5, table['side']
    b, k = start.shape
    count = valid.sum(1)
    rank = torch.arange(k, device=start.device)
    later = rank[None, :] > rank[:, None]
    candidate = later[None] & (side[:, :, None] == side[:, None, :]) & active[:, None, :]
    next_start = torch.where(candidate, start[:, None, :], torch.inf).amin(-1)
    clock = torch.arange(valid.shape[1], device=start.device, dtype=start.dtype)[None, :, None]
    gate = active & (end >= 0) & (end <= count[:, None]-1)
    weight = ((clock >= end[:, None]) & (clock < next_start[:, None]) & gate[:, None]).to(valid)
    weight = weight*valid[..., None]
    first = torch.stack([torch.where(active & (side == s), start, torch.inf).amin(-1) for s in (0, 1)], -1)
    initial = (clock < first[:, None]).to(valid)*valid[..., None]
    return dict(event=weight, initial=initial, touchdown=gate.to(valid), next_start=next_start)

def targets(native, planned, rotation, table, valid):
    bi = torch.arange(len(native), device=native.device)[:, None]
    ki = torch.arange(table['end'].shape[1], device=native.device)[None]
    side = table['side']
    ankle = native[:, :, [7, 8]]
    marker = native[:, :, 60:66].reshape(*valid.shape, 2, 3, 3).mean(-2)
    offset = F.pad(table['landing'][..., :1], (0, 2))+F.pad(table['landing'][..., 1:], (2, 0))
    goal = sample(planned, table['end'])+(yaw_axes(sample(rotation, table['end']))@offset[..., None]).squeeze(-1)
    goal = goal+sample((ankle-marker).detach(), table['end'])[bi, ki, side]
    endankle = sample(ankle, table['end'])[bi, ki, side]
    goal = torch.stack((goal[..., 0], endankle[..., 1].detach(), goal[..., 2]), -1)
    return goal, endankle

def support_values(native, planned, rotation, table, valid, root=None):
    """Keep root/landing gradients, with detached anatomy and gate/count."""
    root = native[:, :, 0] if root is None else root
    goal, endankle = targets(native, planned, rotation, table, valid)
    masks = windows(table, valid)
    hips = root[:, :, None]+(native[:, :, [1, 2]]-native[:, :, :1]).detach()
    length = ((native[:, :, [1, 2]]-native[:, :, [4, 5]]).norm(dim=-1)
              +(native[:, :, [4, 5]]-native[:, :, [7, 8]]).norm(dim=-1)).detach()
    side = table['side']
    hip = hips[:, :, None].expand(-1, -1, side.shape[1], -1, -1).gather(
        3, side[:, None, :, None, None].expand(-1, valid.shape[1], -1, 1, 3)).squeeze(3)
    budget = length[:, :, None].expand(-1, -1, side.shape[1], -1).gather(
        3, side[:, None, :, None].expand(-1, valid.shape[1], -1, 1)).squeeze(3)
    event_excess = F.relu((hip-goal[:, None]).norm(dim=-1)-.98*budget)
    first = (valid > .5).long().argmax(1)
    initial = native[torch.arange(len(native), device=native.device), first][:, [7, 8]].detach()
    initial_excess = F.relu((hips-initial[:, None]).norm(dim=-1)-.98*length)
    return dict(excess=torch.cat((initial_excess, event_excess), -1),
                support_mask=torch.cat((masks['initial'], masks['event']), -1),
                landing_error=(endankle-goal)[..., [0, 2]], landing_mask=masks['touchdown'])
