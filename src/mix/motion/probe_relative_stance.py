"""Fit and replay a role-relative root head on equal-source training windows."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mix.motion.directional_stance import directional_target
from mix.motion.probe_root_stance import (atomic_save, calibrated_radii, flow, geometry, inference,
                                         load_cache, runtime, selected_rows, sha256, to_device, write_json)
from mix.motion.relative_stance import RelativeStance, stance_features


def run(checkpoint, manifest, output, count, steps, seed, endpoint=False):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    digest = sha256(checkpoint)
    saved, contact, epoch = runtime.read_motion_checkpoint(checkpoint, digest)
    model, _ = runtime.load_model(saved)
    cache_paths = runtime.read(manifest)['cache_roots']
    caches = {s: load_cache(p, 'train')[0] for s, p in cache_paths.items()}
    assert all(c['contact_sha256'] == contact for c in caches.values())
    radii = calibrated_radii(model)
    records = []
    tensors = []
    rows = selected_rows(caches, count, seed, directional=True)
    # Each source contributes the same number of windows to each optimization
    # pass. OMOMO alternates between the two observed slots across passes.
    schedule = {s: {a: [] for a in (0,1)} for s in caches}
    with torch.no_grad():
        for j,(source, idx, slot) in enumerate(rows):
            slots = [None] if slot is None else [slot, 1-slot]
            data = to_device(caches[source]['pairs'][idx])
            cond = inference(data)
            for turn, actor in enumerate(slots):
                with model.observed_actor(actor):
                    motion = flow(model, cond, seed+j, False)
                    world = geometry(model, motion, data)['world']
                    goals, _ = directional_target(model, world, data, cond, radii, actor)
                    features, basis = stance_features(world[:,:,0], cond)
                valid = cond['frame_valid'].bool().clone()
                if actor is not None:
                    valid[1-actor] = False
                local = torch.einsum('bti,bij->btj', goals[..., [0,2]], basis)
                i = len(tensors)
                tensors.append((features[valid],local[valid]))
                records.append(dict(dataset=source,index=idx,slot=actor,seed=seed+j,
                                    source_id=caches[source]['rows'][idx]['source_id']))
                schedule[source][turn].append(i)
                if actor is None:
                    schedule[source][1].append(i)
            if (j+1)%16 == 0:
                print('prepared windows',j+1,flush=True)
    head = RelativeStance().cuda()
    optimizer = torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.001)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        turn = (step // 8) % 2
        ids = [int(i) for src in caches for i in rng.choice(schedule[src][turn],8,replace=False)]
        losses=[]
        for i in ids:
            x, y = tensors[i]
            pred = .22 * torch.tanh(head.layers(x))
            loss = F.smooth_l1_loss(pred/.06, y/.06, reduction='none').mean(-1)
            weight = torch.where(y.norm(dim=-1) > .05, 2., 1.)
            losses.append((weight*loss).sum()/weight.sum())
        optimizer.zero_grad(set_to_none=True)
        torch.stack(losses).mean().backward()
        optimizer.step()
    model.relative_stance = head.eval()
    model.relative_stance_endpoint = endpoint
    audit = []
    with torch.no_grad():
        for j, (source,idx,actor) in enumerate(rows):
            data = to_device(caches[source]['pairs'][idx])
            cond = inference(data)
            with model.observed_actor(actor):
                del model.relative_stance
                world = geometry(model,flow(model,cond,seed+j,False),data)['world']
                goal,_ = directional_target(model,world,data,cond,radii,actor)
                model.relative_stance = head
                updated = geometry(model,flow(model,cond,seed+j,False),data)['world']
            pred = (updated[:,:,0]-world[:,:,0])[...,[0,2]]
            gt = goal[...,[0,2]]
            actor_rows=[]
            for a in range(len(world)):
                valid = (gt[a].norm(dim=-1)>.05) & cond['frame_valid'][a].bool()
                if not valid.any():
                    continue
                actual, wanted = pred[a,valid], gt[a,valid]
                progress = (actual*F.normalize(wanted,dim=-1)).sum(-1)
                actor_rows.append(dict(actor=a,n=int(valid.sum()),target=float(wanted.norm(dim=-1).sum()),
                                       along=float(progress.sum()),residual=float((wanted-actual).norm(dim=-1).sum()),
                                       positive=int((progress>0).sum()),mean_vector=wanted.mean(0).tolist()))
            audit.append(dict(id=caches[source]['rows'][idx]['source_id'],actors=actor_rows))
    cfg = dict(saved['model_config'],relative_stance_enabled=True,relative_stance_endpoint=endpoint)
    compact = dict(model_config=cfg, model_state_dict=model.state_dict(), gait_template_bank=saved['gait_template_bank'],
                   arm_prior=saved['arm_prior'], format='stacom_motion_inference', source_sha256=digest,
                   contact={'sha256':contact}, display_epoch=epoch,global_step=saved['global_step']+steps)
    atomic_save(compact,output/'motion.pkl')
    write_json(output/'train.json',dict(parent=str(checkpoint),parent_sha256=digest,cache_roots=cache_paths,
               train_contact_sha256=contact,updates=steps,seed=seed,examples=records,train_replay=audit))
    print('saved',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--cache-manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--endpoint',action='store_true')
    args=p.parse_args()
    run(args.checkpoint,args.cache_manifest,args.output,32,128,103,args.endpoint)
