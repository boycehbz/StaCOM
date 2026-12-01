"""Training-only root targets evaluated on the moving object's actual trajectory."""
import torch
from torch.nn import functional as F

from mix.motion.gait.locomotion import world_points
from mix.motion.volume_collision import SEGMENTS
from utils.distance import query_distance


def step_paths(options, starts, ends, count):
    """Settle on the next stance during swing, and hold the offset while planted."""
    n = len(options)
    events = sorted((max(0, int(a)), min(n - 1, int(b)))
                    for a, b in zip(starts[:count].tolist(), ends[:count].tolist())
                    if 0 <= a < b < n)
    # Adjacent alternating steps can overlap. Keep both landings as anchors.
    paths = torch.empty_like(options)
    first = events[0][0] if events else n
    prev = options[:max(1, first)].mean(0)
    paths[:first] = prev
    landed = first
    for i, (start, end) in enumerate(events):
        start = max(start, landed)
        if end <= start:
            continue
        next_start = events[i + 1][0] if i + 1 < len(events) else n
        goal = options[end:max(end + 1, next_start)].mean(0)
        paths[landed:start] = prev
        phase = torch.linspace(0, 1, end - start + 1, device=options.device)
        phase = (phase.square() * (3 - 2 * phase))[:, None, None]
        paths[start:end + 1] = torch.lerp(prev, goal, phase)
        prev, landed = goal, end
    paths[landed:] = prev
    return paths


def penetration(centres, radii, shift, data):
    points = centres[:, None] + shift[:, :, None, None]
    frame = data['motion_frame'][0]
    local = torch.einsum('tji,tnj->tni', frame[:, :3, :3],
                         points.flatten(1, 3) - frame[:, None, :3, 3])
    signed, reliable = query_distance(local[None], data)
    return ((radii - signed.reshape(points.shape[:-1]) - .003).relu()
            * reliable.reshape(points.shape[:-1])).amax((-1, -2))


@torch.no_grad()
def directional_target(model, world, data, cond, radii, observed):
    valid = cond['frame_valid'].bool()
    active = cond['contact_valid'].reshape(*valid.shape, 2).bool()
    contacts = world_points(cond['contact_points'].reshape(*valid.shape, 2, 3), cond)
    reference = world_points(data['native_joints'][:, :, :1], data)[:, :, 0]
    delta = torch.zeros_like(reference)
    geometry = {k: data.get('training_body_' + k, data[k]) for k in
                ('collision_grid', 'collision_hi', 'collision_lo', 'collision_scale')}
    mix = torch.linspace(0, 1, 9, device=world.device)[:, None]
    lower = torch.stack([torch.lerp(world[:, :, a, None], world[:, :, b, None], mix)
                         for a, b, _, _ in SEGMENTS[4:]], 2)
    for actor in ([observed] if observed is not None else range(len(world))):
        n = int(valid[actor].sum())
        if not n:
            continue
        sl = (slice(actor, actor + 1), slice(0, n))
        geom = {k: v[actor:actor + 1] for k, v in geometry.items()}
        geom.update({k: data[k][sl] for k in ('obj_pose', 'motion_frame')})
        root = world[actor, :n, 0]
        obj = geom['obj_pose'][0, :, :3, 3]
        truth = reference[actor, :n]
        mask = root.new_tensor([1., 0., 1.])
        err = (truth - root) * mask
        side = F.normalize((truth - obj) * mask, dim=-1)
        tangent = torch.stack((-side[:, 2], side[:, 1], side[:, 0]), -1)
        # Estimate travel over a local window so turns do not cancel out.
        t = torch.arange(n, device=world.device)
        travel = F.normalize((obj[(t + 6).clamp_max(n - 1)] - obj[(t - 6).clamp_min(0)]) * mask,
                             dim=-1, eps=.04)
        along = (err * travel).sum(-1, keepdim=True)
        leg = lower[actor, :n]
        zero = torch.zeros_like(root[:, None])
        base = penetration(leg, radii[4:], zero, geom)
        # The recorded root can itself collide. Include outward and tangential
        # exits independently, then check geometry instead of trusting that root.
        urgency = F.max_pool1d(base.T[None], 13, stride=1, padding=6)[0].T
        magnitude = (urgency * 4).clamp(max=.18)
        ref_shift = F.normalize(err, dim=-1) * (err.norm(dim=-1, keepdim=True) - .07).clamp(0, .22)
        forward = travel * (along.abs() - .07).clamp(0, .22) * along.sign()
        options = [torch.zeros_like(root), ref_shift, forward]
        for axis in (side, -side, tangent, -tangent):
            options.extend([axis * magnitude, ref_shift * .5 + axis * magnitude])
        paths = step_paths(torch.stack(options, 1), data['event_target_start'][actor],
                           data['event_target_end'][actor], int(data['event_target_count'][actor]))
        # Also check the halfway translation. A clear destination on the other
        # side of a thin object does not make the intended move a valid exit.
        paths = torch.cat([paths, paths[:, 1:] * .5], 1)
        risk = penetration(leg, radii[4:], paths, geom)
        middle = penetration(leg, radii[4:], paths * .5, geom)
        arm = world[actor, :n, [16, 17]]
        reach = (arm - world[actor, :n, [18, 19]]).norm(dim=-1)
        reach += (world[actor, :n, [18, 19]] - world[actor, :n, [20, 21]]).norm(dim=-1) + .10
        excess = ((arm[:, None] + paths[:, :, None] - contacts[actor, :n, None]).norm(dim=-1)
                  - reach[:, None]).relu() * active[actor, :n, None]
        safe = (excess - excess[:, :1]).amax((0, 2)) <= .005
        for depth in (risk, middle):
            safe &= (depth.amax(0) <= base.max() + .001)
            safe &= ((depth > .01).sum(0) <= (base > .01).sum())
            safe &= ((depth - base).masked_fill(base > .01, 0).amax(0) <= .01)
        # Preserve the recorded actor side; allow a misplaced parent to return.
        alignment = ((root[:, None] + paths - obj[:, None]) * side[:, None]).sum(-1)
        safe &= ((-alignment).relu() - (-alignment[:, :1]).relu()).amax(0) <= .002
        if observed is None:
            other = 1 - actor
            body = world[actor, :n, [0, 9, 1, 2, 4, 5]]
            partner = world[other, :n, [0, 9, 1, 2, 4, 5]] + delta[other, :n, None]
            gap = (body[:, None, :, None] + paths[:, :, None, None] -
                   partner[:, None, None]).norm(dim=-1).amin((-1, -2))
            safe &= ((.25 - gap).relu() - (.25 - gap[:, :1]).relu()).amax(0) <= .002
        remaining = err[:, None] - paths
        cost = ((remaining.norm(dim=-1) - .07).relu() / .12).square().mean(0)
        cost += (((remaining * travel[:, None]).sum(-1).abs() - .07).relu() / .12).square().mean(0)
        cost += (risk / .025).square().mean(0) + .4 * (risk.amax(0) / .025).square()
        cost += .12 * (paths.norm(dim=-1) / .12).square().mean(0)
        best = cost.masked_fill(~safe, torch.inf).argmin()
        delta[actor, :n] = paths[:, best]
    return delta, valid & (delta.norm(dim=-1) > .001)
