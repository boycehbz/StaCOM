"""Continue the root-stance probe for full, equal-source MIX epochs."""
import argparse
from collections import Counter
from pathlib import Path
import time

import torch

from mix.demo import runtime
from mix.motion.checkpoint_io import atomic_save, inference
from mix.motion.contact_support import geometry
from mix.motion.data import load_cache
from mix.motion.device import to_device
from mix.motion.probe_root_stance import flow, stance_target, update_root
from mix.motion.train import MixedOrder
from mix.motion.volume_collision import calibrated_radii
from utils.io import sha256, write_json


def run(checkpoint, output, epochs, lr, seed, resume):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=resume)
    parent_hash = sha256(checkpoint)
    saved, contact, first_epoch = runtime.read_motion_checkpoint(checkpoint, parent_hash)
    if not saved['epoch_completed']:
        raise ValueError('Start at a completed epoch')
    model, _ = runtime.load_model(saved)
    model.eval()
    head = model.root_residual_v23
    head.requires_grad_(True)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr)
    original = {k: v.detach().clone() for k, v in head.named_parameters()}
    cache_paths = runtime.read(checkpoint.parent/'run_manifest.json')['cache_roots']
    caches = {k: load_cache(path, 'train')[0] for k, path in cache_paths.items()}
    if any(c['contact_sha256'] != contact for c in caches.values()):
        raise ValueError('Training contact cache mismatch')
    order = MixedOrder(len(caches['core4d']['rows']), len(caches['omomo']['rows']))
    state = saved['mixed_order_state']
    if (order.core_count,order.omomo_count) != (state['core_count'],state['omomo_count']):
        raise ValueError('Checkpoint dataset sizes differ from training caches')
    for key in ('omomo_order','cursor','visits','source_steps'):
        setattr(order,key,state[key])
    order.generator.set_state(state['generator'])
    schedules = [order.epoch() for _ in range(epochs)]
    trace = []
    done = 0
    signature = dict(parent_sha256=parent_hash, epochs=epochs, lr=lr, seed=seed)
    resume_path = output/'progress.pkl'
    if resume:
        progress = torch.load(resume_path, map_location='cpu', weights_only=False)
        if progress['signature'] != signature:
            raise ValueError('Run settings changed at resume')
        head.load_state_dict(progress['head'])
        optimizer.load_state_dict(progress['optimizer'])
        trace, done = progress['trace'], progress['done']
    refs = {}
    radii = calibrated_radii(model)
    tick = time.monotonic()
    for index, schedule in enumerate(schedules):
        display_epoch = first_epoch+index+1
        if len({i for src,i,_ in schedule if src=='core4d'}) != order.core_count:
            raise RuntimeError('Missing Core4D training windows')
        for j, (source, idx, actor) in enumerate(schedule):
            step = index*len(schedule)+j+1
            if step <= done:
                continue
            data = to_device(caches[source]['pairs'][idx])
            cond = inference(data)
            key = (source, idx, actor)
            sample_seed = seed + idx if source == 'core4d' else seed + order.core_count + 2*idx + actor
            with model.observed_actor(actor):
                if key not in refs:
                    current = {k: v.detach().clone() for k,v in head.named_parameters()}
                    try:
                        with torch.no_grad():
                            head.load_state_dict(original)
                            motion = flow(model, cond, sample_seed, False)
                            world = geometry(model,motion,data)['world']
                            delta, affected = stance_target(model,world,data,cond,radii,actor)
                            initial = model.last_motion_plan['position'].detach()
                            refs[key] = (initial.cpu(),delta.cpu(),affected.cpu())
                    finally:
                        head.load_state_dict(current)
                initial,delta,affected = (v.cuda() for v in refs[key])
                loss = update_root(model,cond,sample_seed,initial,delta,affected,actor,optimizer)
            trace.append(dict(epoch=display_epoch, dataset=source, index=idx, slot=actor,
                              source_id=caches[source]['rows'][idx]['source_id'],
                              targeted_frames=int(affected.sum()), loss=loss))
            if step%50==0 or j+1 == len(schedule):
                atomic_save(dict(signature=signature, done=step, head=head.state_dict(),
                                 optimizer=optimizer.state_dict(), trace=trace), resume_path)
                print('epoch',display_epoch,'batch',j+1,'of',len(schedule),'total',step,
                      'elapsed',round(time.monotonic()-tick),flush=True)
        compact = {k:saved[k] for k in ('model_config','gait_template_bank','arm_prior')}
        compact.update(format='stacom_motion_inference', model_state_dict=model.state_dict(),
                       source_sha256=parent_hash, contact={'sha256':contact},display_epoch=display_epoch,
                       global_step=saved['global_step']+(index+1)*len(schedule))
        ep_file=output/f'epoch_{display_epoch:03}.pkl'
        if done < (index+1)*len(schedule) or not ep_file.exists():
            atomic_save(compact,ep_file)
    expected=epochs*2*order.core_count
    if len(trace)!=expected or not torch.equal(head.weight[1],original['weight'][1]) or not torch.equal(head.bias[1],original['bias'][1]):
        raise RuntimeError('Update count or frozen height changed')
    for epoch in range(first_epoch+1, first_epoch+epochs+1):
        if Counter(x['dataset'] for x in trace if x['epoch']==epoch)!=dict(core4d=order.core_count,omomo=order.core_count):
            raise RuntimeError('Source imbalance')
    write_json(output/'train.json',dict(signature, parent=str(checkpoint),parent_epoch=first_epoch,
               parent_step=saved['global_step'], train_contact_sha256=contact, updates=expected,
               windows_per_dataset_per_epoch=order.core_count, examples=trace,
               model=str(output/f'epoch_{first_epoch+epochs:03}.pkl')))
    print('Finished', expected, 'updates',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--seed',type=int,default=103)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    run(args.checkpoint,args.output,args.epochs,args.lr,args.seed,args.resume)
