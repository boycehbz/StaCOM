"""Fine-tune only the horizontal residual in a pretrained root planner.

Train split predictions supply the conditions. A frozen copy of the parent's
eight-step predictions supplies body offsets and a reference on safe frames.
The geometry teacher is used only to train the existing root head.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mix.demo import runtime
from mix.motion.checkpoint_io import atomic_save, inference
from mix.motion.contact_support import geometry
from mix.motion.data import load_cache
from mix.motion.device import to_device
from mix.motion.gait.locomotion import world_points
from mix.motion.shape import apply_identity
from mix.motion.volume_collision import SEGMENTS, calibrated_radii
from model.backbone import NewMotionModel
from utils.distance import query_distance
from utils.io import sha256, write_json


@torch.no_grad()
def stance_target(model, world, data, cond, radii, observed):
    valid = cond['frame_valid'].bool()
    active = cond['contact_valid'].reshape(*valid.shape, 2).bool()
    angles = torch.arange(12, device=world.device) * (torch.pi / 6)
    directions = torch.stack((angles.cos(), angles * 0, angles.sin()), -1)
    lengths = world.new_tensor([.04, .08, .12, .18, .24, .30])
    offsets = torch.cat((world.new_zeros(1, 3), (directions[:, None] * lengths[None, :, None]).flatten(0, 1)))
    u = torch.linspace(0., 1., 9, device=world.device)[None, None, :, None]
    centers = torch.stack([world[:, :, a, None] * (1-u) + world[:, :, b, None] * u
                           for a, b, _, _ in SEGMENTS[4:]], 2)
    points = centers[:, :, None] + offsets[None, None, :, None, None]
    frame = data['motion_frame']
    local = torch.einsum('btji,btnj->btni', frame[..., :3, :3],
                         points.flatten(2, 4) - frame[..., None, :3, 3])
    fine = dict(data)
    if 'training_body_collision_grid' in data:
        for key in ('grid', 'hi', 'lo', 'scale', 'watertight'):
            fine['collision_' + key] = data['training_body_collision_' + key]
    signed, reliable = query_distance(local, fine)
    depth = (F.relu(radii[None, None, None, 4:] - signed.reshape(points.shape[:-1]) - .003)
             * reliable.reshape(points.shape[:-1])).amax((-1, -2))
    contacts = world_points(cond['contact_points'].reshape(*valid.shape, 2, 3), cond)
    arms = (world[:, :, [16, 17]] - world[:, :, [18, 19]]).norm(dim=-1)
    arms += (world[:, :, [18, 19]] - world[:, :, [20, 21]]).norm(dim=-1) + .10
    shoulder = world[:, :, [16, 17]]
    goals = torch.zeros_like(world[:, :, 0])
    eligible = torch.zeros_like(valid)
    for actor in ([observed] if observed is not None else range(len(world))):
        n = int(valid[actor].sum())
        hits = active[actor, :n].any(-1).nonzero().flatten()
        if not len(hits):
            continue
        # Constant translation per boundary stance, tapered into the approach or release.
        for start, end in ((0, int(hits[0])), (int(hits[-1]) + 1, n)):
            if end-start < 5:
                continue
            sl = slice(start, end)
            risk = depth[actor, sl]
            if int((risk[:, 0] > .02).sum()) < 3:
                continue
            t = torch.arange(n, device=world.device)
            taper = (1 - (t - t.clamp(start, end-1)).abs() / 12).clamp(0, 1)
            taper = taper.square() * (3 - 2*taper)
            shift = taper[:, None, None, None] * offsets[None, :, None]
            dist = (shoulder[actor, :n, None] + shift - contacts[actor, :n, None]).norm(dim=-1)
            excess = F.relu(dist-arms[actor, :n, None])
            worsening = (F.relu(excess-excess[:, :1]) * active[actor, :n, None]).amax((0, 2))
            # Prefer the closest small shift that clears the whole standing interval.
            severe = F.relu(risk-.008)
            scores = (severe.square().mean(0) + .4*severe.square().amax(0)) / .03**2
            scores += .12*(offsets.norm(dim=-1)/.12).square() + 8*(worsening/.04).square()
            best = int(scores.argmin())
            if best and scores[best] < scores[0]:
                goals[actor, :n] += taper[:, None]*offsets[best]
                eligible[actor, :n] |= taper > 0
    return goals, eligible


def flow(model, cond, seed, train_last):
    valid = cond['frame_valid']
    generator = torch.Generator(device=valid.device).manual_seed(int(seed))
    x = torch.randn(*valid.shape, model.input_feats, generator=generator, device=valid.device)
    for i in range(8):
        with torch.set_grad_enabled(train_last and i == 7):
            x = x-model._predict_velocity(x, cond, x.new_full((len(x),), 1-i/8))/8
    return apply_identity(NewMotionModel._decode_motion(model, x, frame_valid=valid), cond)


def update_root(model, cond, seed, initial, delta, affected, actor, optimizer):
    head = model.root_residual_v23
    flow(model, cond, seed, True)
    diff = (model.last_motion_plan['position']-initial)[..., [0,2]]
    valid = cond['frame_valid'].bool().clone()
    if actor is not None:
        valid[1-actor] = False
    moving = valid & affected
    quiet = valid & ~affected
    loss = F.smooth_l1_loss(diff[valid]/.06, delta[..., [0,2]][valid]/.06)
    if moving.any():
        loss = loss + F.smooth_l1_loss(diff[moving]/.06, delta[..., [0,2]][moving]/.06)
    if quiet.any():
        loss = loss + F.smooth_l1_loss(diff[quiet]/.03, torch.zeros_like(diff[quiet]))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for parameter in head.parameters():
        parameter.grad[1].zero_()  # world height is frozen
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())


def selected_rows(caches, count, seed, directional=False):
    rng = np.random.default_rng(seed)
    core, omomo = caches['core4d']['rows'], caches['omomo']['rows']
    boards = [i for i,r in enumerate(core) if 'board' in Path(r['mesh']).stem.lower()]
    others = sorted(set(range(len(core))) - set(boards))
    half = count//2
    if directional:
        selected = rng.choice(len(core), count, replace=False)
    else:
        selected = list(rng.choice(boards, half, replace=False)) + list(rng.choice(others, count-half, replace=False))
    people = rng.choice(len(omomo), count, replace=False)
    return [(source, int(i), actor) for j in range(count)
            for source, i, actor in [('core4d', selected[j], None), ('omomo', people[j], j % 2)]]


def train(checkpoint, output, count, passes, lr, seed, directional=False, cache_manifest=None):
    if count < 2 or passes < 1:
        raise ValueError('Need at least two windows per dataset and one pass')
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    parent_hash = sha256(checkpoint)
    saved, contact, epoch = runtime.read_motion_checkpoint(checkpoint, parent_hash)
    model, _ = runtime.load_model(saved)
    model.eval()
    head = model.root_residual_v23
    head.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    base = json.loads((cache_manifest or checkpoint.parent/'run_manifest.json').read_text())
    caches = {name: load_cache(path, 'train')[0] for name, path in base['cache_roots'].items()}
    assert all(cache['contact_sha256'] == contact for cache in caches.values())
    rows = selected_rows(caches, count, seed, directional)
    target_fn = stance_target
    if directional:
        from mix.motion.directional_stance import directional_target
        target_fn = directional_target
    radii = calibrated_radii(model)
    examples = []
    log = []
    for j, (source, idx, actor) in enumerate(rows):
        pair = caches[source]['pairs'][idx]
        data = to_device(pair)
        cond = inference(data)
        with model.observed_actor(actor), torch.no_grad():
            motion = flow(model, cond, seed+j, False)
            world = geometry(model, motion, data)['world']
            target, affected = target_fn(model, world, data, cond, radii, actor)
            initial = model.last_motion_plan['position'].detach().clone()
        examples.append((initial.cpu(), target.cpu(), affected.cpu()))
        log.append(dict(dataset=source, index=idx, source_id=caches[source]['rows'][idx]['source_id'],
                        slot=actor, targeted_frames=int(affected.sum()), shift_max_cm=float(target.norm(dim=-1).max()*100)))
        if (j+1)%8 == 0:
            print('target windows', j+1, 'active', sum(x['targeted_frames']>0 for x in log), flush=True)
    if not any(row['targeted_frames'] for row in log):
        raise RuntimeError('No geometry target encountered in train split')
    original = {k:v.detach().clone() for k,v in head.named_parameters()}
    rng = np.random.default_rng(seed+1)
    for cycle in range(passes):
        losses = []
        for j in rng.permutation(len(rows)):
            source, idx, slot = rows[j]
            actor = slot if slot is None or cycle % 2 == 0 else 1-slot
            pair = caches[source]['pairs'][idx]
            if slot is not None and actor != slot:
                # The OMOMO cache stores two actor-specific prediction channels. Recompute
                # this exposure's parent target for the newly observed slot.
                data = to_device(pair)
                cond = inference(data)
                current = {k:v.detach().clone() for k,v in head.named_parameters()}
                with model.observed_actor(actor), torch.no_grad():
                    head.load_state_dict(original)
                    motion = flow(model, cond, seed+j, False)
                    world = geometry(model, motion, data)['world']
                    delta, affected = target_fn(model, world, data, cond, radii, actor)
                    initial = model.last_motion_plan['position'].detach().clone()
                    head.load_state_dict(current)
            else:
                cond = inference(to_device(pair))
                initial, delta, affected = [v.cuda() for v in examples[j]]
            with model.observed_actor(actor):
                loss = update_root(model, cond, seed+j, initial, delta, affected, actor, opt)
            losses.append(loss)
        print('pass', cycle+1, 'loss', np.mean(losses), flush=True)
    assert torch.equal(head.weight[1], original['weight'][1]) and torch.equal(head.bias[1], original['bias'][1])
    delta_norm = float((head.weight-original['weight']).norm().detach())
    if delta_norm == 0:
        raise RuntimeError('Root head did not update')
    updates = passes*len(rows)
    compact = {k:saved[k] for k in ('model_config','gait_template_bank','arm_prior')}
    compact.update(format='stacom_motion_inference', model_state_dict=model.state_dict(), source_sha256=parent_hash,
                   contact={'sha256':contact}, display_epoch=epoch, global_step=saved['global_step']+updates)
    atomic_save(compact, output/'motion.pkl')
    write_json(output/'train.json', dict(parent=str(checkpoint), parent_sha256=parent_hash, train_contact_sha256=contact,
               updates=updates, passes=passes, lr=lr, seed=seed, root_head_delta_norm=delta_norm,
               directional=directional, cache_roots=base['cache_roots'], examples=log))
    print('completed', updates, 'updates', delta_norm, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--windows-per-dataset', type=int, default=32)
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--lr', type=float, default=.0003)
    parser.add_argument('--seed', type=int, default=103)
    parser.add_argument('--directional', action='store_true')
    parser.add_argument('--cache-manifest', type=Path)
    args = parser.parse_args()
    train(args.checkpoint, args.output, args.windows_per_dataset, args.passes, args.lr, args.seed,
          args.directional, args.cache_manifest)
