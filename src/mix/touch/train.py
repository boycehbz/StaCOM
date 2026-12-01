"""Scratch mixed four-hand contact training, followed by a durable completion receipt."""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from mix.touch.gradients import clip_joint_gradients
from mix.paths import SOURCE_ROOT
from utils.storage import ROOT, SLOTS, periodic_snapshot, sha256
from model.contact import DoubleFixedContactModel, MODEL_VERSION, load_checkpoint
from mix.touch.dataset import (prepare_cache, MixedContactDataset, BalancedSourceSampler)
from mix.training_metadata import unpack_checkpoint, pack_checkpoint, write_report as write_json
from mix.touch.losses import mixed_losses, align


@torch.no_grad()
def evaluate(model, dataset, device, batch_size=4, workers=0):
    model.eval(); statistics = {}
    # Evaluate each OMOMO sequence twice, once in each output slot. Evaluation
    # never chooses the easier slot and cannot hide an untrained second actor.
    tokens = [(i, slot) for i, row in enumerate(dataset.rows)
              for slot in ((0,1) if row['source']==1 else (0,))]
    loader = DataLoader(dataset, batch_size=batch_size, sampler=tokens, num_workers=workers)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        output = model(batch)
        # CORE matching follows point-error evaluation in the original model.
        errors = []
        for swap in (False, True):
            target = batch['contact_points'].flip(2) if swap else batch['contact_points']
            valid = batch['contact_valid'].flip(2) if swap else batch['contact_valid']
            mask = valid*batch['frame_valid'][:,:,None,None]
            errors.append(((output['pred_contact_points']-target).norm(dim=-1)*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1))
        swaps = (batch['source']==0)&(errors[1]<errors[0])
        target = align(batch['contact_points'],swaps)
        valid = align(batch['contact_valid'],swaps)>.5
        real = (batch['frame_valid'][:,:,None,None]>.5)&(batch['actor_mask'][:,None,:,None]>.5)
        real = real.expand_as(valid)
        prediction = output['pred_contact_valid']>.5
        distance = (output['pred_contact_points']-target).norm(dim=-1)
        for source in (0,1):
            for actor in (0,1):
                key = f"{'core4d' if source==0 else 'omomo'}/person{actor}"
                row = statistics.setdefault(key,dict(error_sum=0.,contacts=0,tp=0,fp=0,fn=0,tn=0))
                mask = real[:,:,actor]&(batch['source']==source)[:,None,None]
                yes, pred = valid[:,:,actor], prediction[:,:,actor]
                row['error_sum'] += float((distance[:,:,actor]*mask*yes).sum())
                row['contacts'] += int((mask&yes).sum())
                for name, values in [('tp',pred&yes),('fp',pred&~yes),('fn',~pred&yes),('tn',~pred&~yes)]:
                    row[name] += int((values&mask).sum())
    rows = {}
    for key, row in statistics.items():
        rows[key] = dict(point_error_cm=100*row['error_sum']/max(row['contacts'],1),
            contacts=row['contacts'],recall=row['tp']/max(row['tp']+row['fn'],1),
            false_positive_rate=row['fp']/max(row['fp']+row['tn'],1))
    # Equal dataset and actor weighting, with geometry and release jointly used.
    score = sum(row['point_error_cm']+10*(1-row['recall']+row['false_positive_rate']) for row in rows.values())/len(rows)
    return dict(score=score, actors=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'output/mix_result/touch/standalone')
    p.add_argument('--cache-root',type=Path,default=ROOT/'output/mix_result/touch/cache')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--worker',type=int,default=6,help='Data loader workers for training and validation')
    p.add_argument('--accumulation',type=int,default=8)
    p.add_argument('--learning-rate',type=float,default=1e-4)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=20261110)
    p.add_argument('--from-scratch',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--smoke-windows',type=int,default=0)
    p.add_argument('--calibration-omomo-windows',type=int,default=128)
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accumulation)<1: p.error('Positive epoch/batch/accumulation required')
    if a.worker < 0: p.error('--worker must be nonnegative')
    if a.resume and a.from_scratch: p.error('--resume and --from-scratch are mutually exclusive')
    if not a.resume and not a.from_scratch and not a.prepare_only: p.error('Explicit --from-scratch is required for a new run')
    if a.smoke_windows and ROOT/'output/temper' not in a.output.resolve().parents:
        p.error('Smoke outputs must be inside output/temper')
    torch.set_num_threads(2); torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    if a.output.resolve() == ROOT/'output/mix_result/touch/baseline':
        p.error('Choose a training output separate from the published contact checkpoint')
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'last.pkl').exists() and not a.resume: raise FileExistsError('Refusing to overwrite an existing run; use --resume')
    started = time.monotonic()
    write_json(a.output/'status.json',dict(status='preparing_cache',from_scratch=not a.resume,epochs=a.epochs))
    cache = prepare_cache(a.cache_root,seed=a.seed,limit=a.smoke_windows or None)
    if a.prepare_only:
        print(json.dumps(dict(event='cache_complete',cache=str(cache))),flush=True)
        write_json(a.output/'status.json',dict(status='cache_ready',cache=str(cache)))
        return
    train = MixedContactDataset(cache,'train')
    calibration = MixedContactDataset(cache,'calibration')
    # Select fixed OMOMO calibration windows by sorted sequence/index. This
    # controls repeated validation cost without ever loading the official test.
    ids = calibration.source_indices[1]
    if a.calibration_omomo_windows and len(ids)>a.calibration_omomo_windows:
        chosen = {ids[i] for i in np.linspace(0,len(ids)-1,a.calibration_omomo_windows,dtype=int)}
        calibration.rows = [r for i,r in enumerate(calibration.rows) if r['source']==0 or i in chosen]
    sampler = BalancedSourceSampler(train,a.seed)
    loader = DataLoader(train,batch_size=a.batch_size,sampler=sampler,num_workers=a.worker,
                        pin_memory=a.device.startswith('cuda'))
    model = DoubleFixedContactModel(fps=15,release_context=True).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs,eta_min=1e-6)
    config = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()}
    config.update(initialization='random',model_version=MODEL_VERSION,fps=15,threshold_m=.1,
        dry_run=bool(a.smoke_windows),smoke=bool(a.smoke_windows),
        data_root=str(ROOT/'data/smplx/core4d/contacts_10cm'),
        cache_root=str(ROOT/'data/smplx/core4d/contacts_10cm/contacts'),
        mixed_cache=str(cache.resolve()),mixed_cache_sha256=sha256(cache),
        loss_version='mix_masked_geometry_release_v1',slot_order=SLOTS,
        sampling='all Core train windows; equally many cycling OMOMO train windows; flip actor every OMOMO cycle',
        absent_actor_policy='all target/validity/relation losses masked; no fabricated negative partner',
        constraints=['point_bce','fixed_position','relative_geometry_all_observed_pairs','point_distribution',
            'validity_weighted_bce','stable_probability','balanced_release_class','boundary','transition',
            'release_stable','occupancy','observed_release'],
        train_windows={str(s):len(v) for s,v in train.source_indices.items()},
        calibration_windows=len(calibration),epoch_samples=len(sampler),
        selection='equal dataset/actor point cm + 10*(miss rate+false positive rate); fixed calibration only')
    start_epoch,best_score,best_epoch,history = 0,float('inf'),None,[]
    if a.resume:
        saved = unpack_checkpoint(torch.load(a.output/'last.pkl',map_location=a.device,weights_only=False))
        if saved['config']['mixed_cache_sha256']!=config['mixed_cache_sha256'] or saved['config']['epochs']!=a.epochs:
            raise ValueError('Resume data/schedule mismatch')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        start_epoch=int(saved['epoch']); best_score=saved['best_score']; best_epoch=saved['best_epoch']
        periodic_snapshot(a.output/'last.pkl', start_epoch)
        history=json.loads((a.output/'history.json').read_text())[:start_epoch]
    else:
        write_json(a.output/'config.json',config)
        snapshot={}
        sources = [path for directory in ('mix/touch', 'model', 'utils') for path in (SOURCE_ROOT/directory).glob('*.py')]
        sources.extend(SOURCE_ROOT/name for name in ('mix/training_metadata.py', 'mix/paths.py', 'mix/compatibility/legacy_training_names.json', 'mix/compatibility/legacy_asset_paths.json'))
        for path in sources:
            relative = path.relative_to(SOURCE_ROOT)
            target = a.output/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            snapshot[str(relative)] = sha256(path)
        write_json(a.output/'source_manifest.json',snapshot)
    def save(name,epoch):
        tmp=a.output/(name+'.tmp')
        torch.save(pack_checkpoint(dict(model_version=MODEL_VERSION,slot_order=SLOTS,model_config=model.config,
            model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
            epoch=epoch,config=config,best_score=best_score,best_epoch=best_epoch)),tmp)
        tmp.replace(a.output/name)
    try:
        for epoch in range(start_epoch,a.epochs):
            clock=time.monotonic();sampler.set_epoch(epoch);model.train();optimizer.zero_grad(set_to_none=True)
            totals={};counts={};source_slots={str(s):[0,0] for s in (0,1)}
            write_json(a.output/'status.json',dict(status='training',epoch=epoch+1,epochs=a.epochs,from_scratch=True))
            for step,batch in enumerate(loader):
                batch={k:v.to(a.device,non_blocking=True) for k,v in batch.items()}
                output=model(batch);terms,_=mixed_losses(output,batch)
                if not all(torch.isfinite(value) for value in terms.values()): raise RuntimeError('Nonfinite contact loss')
                group_start=step//a.accumulation*a.accumulation
                divisor=min(a.accumulation,len(loader)-group_start)
                (terms['total']/divisor).backward()
                if (step+1)%a.accumulation==0 or step+1==len(loader):
                    norms=clip_joint_gradients(model.network)
                    if not torch.isfinite(norms['total']): raise RuntimeError('Nonfinite contact gradients')
                    optimizer.step();optimizer.zero_grad(set_to_none=True)
                size=len(batch['source'])
                for key,value in terms.items(): totals[key]=totals.get(key,0.)+float(value.detach())*size
                for source in (0,1):
                    source_slots[str(source)]=[source_slots[str(source)][slot]+int(((batch['source']==source)&(batch['actor_mask'][:,slot]>.5)).sum())for slot in (0,1)]
                if (step+1)%25==0 or step+1==len(loader):
                    print(json.dumps(dict(event='batch',epoch=epoch+1,batch=step+1,batches=len(loader),loss=float(terms['total'].detach()),elapsed_seconds=time.monotonic()-clock)),flush=True)
            training_seconds=time.monotonic()-clock
            check=evaluate(model,calibration,a.device,a.batch_size,a.worker);scheduler.step()
            if check['score']<best_score:
                best_score=check['score'];best_epoch=epoch+1;save('best.pkl',epoch+1)
            row=dict(epoch=epoch+1,loss={k:v/len(sampler)for k,v in totals.items()},calibration=check,
                source_actor_supervision=source_slots,training_seconds=training_seconds,epoch_seconds=time.monotonic()-clock,best_epoch=best_epoch)
            history.append(row);write_json(a.output/'history.json',history);save('last.pkl',epoch+1)
            periodic_snapshot(a.output/'last.pkl', epoch+1)
            print(json.dumps(dict(event='epoch_complete',**row)),flush=True)
            write_json(a.output/'status.json',dict(status='training',completed_epochs=epoch+1,epochs=a.epochs,best_epoch=best_epoch,
                last_epoch_seconds=row['epoch_seconds'],elapsed_seconds=time.monotonic()-started))
        if not (a.output/'best.pkl').exists(): raise RuntimeError('Training produced no finite selected checkpoint')
        # Strict load is the handoff compatibility check; completion is written last.
        loaded,_=load_checkpoint(a.output/'best.pkl','cpu');del loaded
        checkpoint=(a.output/'best.pkl').resolve()
        summary=dict(status='complete',epochs=a.epochs,selected_epoch=best_epoch,checkpoint=str(checkpoint),
            checkpoint_sha256=sha256(checkpoint),from_scratch=True,cache=str(cache.resolve()),
            dry_run=bool(a.smoke_windows),smoke=bool(a.smoke_windows),
            fps=15,contact_threshold_m=.10,model_loader='model.contact.load_checkpoint',
            final_test_untouched=True,elapsed_seconds=time.monotonic()-started)
        write_json(a.output/'summary.json',summary);write_json(a.output/'status.json',summary)
    except Exception as error:
        write_json(a.output/'status.json',dict(status='failed',error=repr(error),completed_epochs=len(history),epochs=a.epochs))
        raise


if __name__=='__main__': main()
