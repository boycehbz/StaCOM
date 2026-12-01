"""From-scratch cached mixed motion, all CORE constraints + masked OMOMO."""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
import numpy as np
import torch
from mix.cache_identity import cache_source_digest
from mix.motion.setup import setup
from mix.motion.losses import update, DIRECT, PRED, ROLLOUT, PAIR_ONLY
from mix.motion.statistics import statistics, install_motion_statistics
from mix.motion.validation import validate
from mix.paths import SOURCE_ROOT
from utils.io import now, sha256
from mix.training_metadata import names, unpack_checkpoint, pack_checkpoint, write_report as write_json
from mix.motion.device import to_device
from mix.motion.batching import WindowGradients, load_windows
from model.amp_discriminator import FullBodyAMP, GradientBudget
from mix.motion.checkpoint_io import atomic_save
from utils.storage import periodic_snapshot, snapshot
from model.planner import MODEL_VERSION


class MixedOrder:
    """A full CORE pass plus equal OMOMO updates; no permanent OMOMO subset.

Each OMOMO window changes actor slot on its next exposure. Source-local
schedule counters prevent alternating datasets from losing rollout branches.
"""
    def __init__(self, core_count, omomo_count, seed=42):
        if min(core_count, omomo_count) < 1:
            raise ValueError('Both datasets must contain training windows')
        self.core_count, self.omomo_count = core_count, omomo_count
        self.generator = torch.Generator().manual_seed(seed)
        self.omomo_order = []
        self.cursor = 0
        self.visits = [0]*omomo_count
        self.source_steps = dict(core4d=0, omomo=0)

    def epoch(self):
        result = []
        for index in torch.randperm(self.core_count, generator=self.generator).tolist():
            result.append(('core4d', index, None))
            if self.cursor >= len(self.omomo_order):
                self.omomo_order = torch.randperm(self.omomo_count, generator=self.generator).tolist()
                self.cursor = 0
            chosen = self.omomo_order[self.cursor]
            self.cursor += 1
            actor = (chosen+self.visits[chosen]) % 2
            self.visits[chosen] += 1
            result.append(('omomo', chosen, actor))
        return result

    def state(self):
        return dict(core_count=self.core_count, omomo_count=self.omomo_count,
            omomo_order=self.omomo_order, cursor=self.cursor, visits=self.visits,
            source_steps=self.source_steps, generator=self.generator.get_state())


def main(backend=None):
    setup_fn = setup if backend is None else backend.setup
    update_fn = update if backend is None else backend.update
    validate_fn = validate if backend is None else backend.validate
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--learning-rate', type=float, help='Base motion learning rate before warmup and cosine decay')
    p.add_argument('--contact-checkpoint', type=Path, required=True)
    p.add_argument('--core-cache', type=Path, required=True)
    p.add_argument('--omomo-cache', type=Path, required=True)
    p.add_argument('--preflight', type=int, default=0)
    p.add_argument('--validation-omomo-windows', type=int, default=16)
    p.add_argument('--validate-every', type=int, help='Validate at multiples of this one-based epoch interval')
    p.add_argument('--resume', action='store_true', help='Resume only this MIX run after interruption')
    p.add_argument('--stop-after-updates',type=int,default=0,help='Save and return after N updates relative to this invocation')
    a = p.parse_args()
    if a.batch_size < 1 or a.worker < 0:
        p.error('batch-size must be positive and worker nonnegative')
    if a.learning_rate is not None and (not math.isfinite(a.learning_rate) or a.learning_rate <= 0):
        p.error('learning-rate must be finite and positive')
    if a.stop_after_updates < 0:p.error('stop-after-updates must be nonnegative')
    if a.validate_every is not None and a.validate_every < 1:
        p.error('validate-every must be positive')
    validate_every = a.validate_every or getattr(backend, 'VALIDATE_EVERY', 1)
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume and ((out/'latest.pkl').exists() or (out/'run_manifest.json').exists()):
        raise FileExistsError('A fresh run may not overwrite an existing MIX run')
    if a.preflight and a.preflight < 8:
        p.error('At least 8 updates exercise all three branches for both datasets')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    began = time.monotonic()
    step = 0
    history = []
    best = float('inf')
    def status(stage, **kw):
        value = dict(status=stage, pid=os.getpid(), time=now(), global_step=step,
            elapsed_seconds=time.monotonic()-began, **kw)
        write_json(out/'status.json', value)
        print(json.dumps(names(value)), flush=True)
    try:
        status('initializing_fresh_mixed_model')
        model, cfg, contact = setup_fn(out, a.epochs, a.contact_checkpoint)
        if a.resume and (out/'model_config.json').is_file():
            previous_lr = json.loads((out/'model_config.json').read_text())['lr']
            if a.learning_rate is not None and a.learning_rate != previous_lr:
                raise ValueError('Resume with the original motion learning rate')
            cfg.lr = previous_lr
        elif a.learning_rate is not None:
            cfg.lr = a.learning_rate
        model_class = type(model).__module__+'.'+type(model).__name__
        cfg.amp_revised_statistics_root = str(a.omomo_cache.resolve().parent/'amp_statistics_mix15')
        from mix.motion.data import load_cache
        from mix.motion.audit_data import verify_integrity
        status('loading_verified_mixed_caches')
        sealed_root = a.core_cache.resolve().parent
        if a.omomo_cache.resolve() != (sealed_root/'omomo').resolve():
            raise ValueError('The requested OMOMO cache is outside the verified dataset pair')
        verify_integrity(sealed_root, full=True)
        def read_cache(path, split):
            value, digest = load_cache(path, split)
            value['source_sha256'] = digest
            return value
        train = dict(core4d=read_cache(a.core_cache, 'train'), omomo=read_cache(a.omomo_cache, 'train'))
        calibration = dict(core4d=read_cache(a.core_cache, 'calibration'), omomo=read_cache(a.omomo_cache, 'calibration'))
        if backend is not None and hasattr(backend, 'prepare_cache'):
            for source in train:
                train[source] = backend.prepare_cache(train[source], source, 'train')
                calibration[source] = backend.prepare_cache(calibration[source], source, 'calibration')
        if getattr(cfg, 'sampling_adjacent_v62', False):
            for cache in (train['core4d'], calibration['core4d']):
                if cache['manifest'].get('body_repair', {}).get('version') != 'whole_sequence_flatfoot_v46':
                    raise ValueError('Motion training requires the whole-sequence Core4D flatfoot teacher')
        for source in train:
            for cache in (train[source], calibration[source]):
                if cache['contact_sha256'] != contact['sha256']:
                    raise ValueError(source+' cache must use the NEW MIX contact checkpoint')
                if not a.preflight and cache['manifest']['identity']['limit'] != 0:
                    raise ValueError('Formal training cannot use a limited smoke cache')
            ti = {r['source_id'] for r in train[source]['rows']}
            ci = {r['source_id'] for r in calibration[source]['rows']}
            if ti & ci:
                raise ValueError(source+' train/calibration overlap')
        identity = dict(version='mix_amp_and_motion_equal_dataset_moments_v2', fps=model.motion_fps,
            core4d=train['core4d'].get('identity', train['core4d'].get('source_sha256')),
            omomo=train['omomo'].get('identity', train['omomo'].get('source_sha256')),
            contact_sha256=contact['sha256'], windows={k: len(v['pairs']) for k, v in train.items()},
            feature_code_sha256=cache_source_digest(SOURCE_ROOT/'model/amp_features.py'),
            encoding_code_sha256=cache_source_digest(SOURCE_ROOT/'model/backbone.py'),
            statistics_code_sha256=cache_source_digest(SOURCE_ROOT/'mix/motion/statistics.py'))
        status('preparing_train_only_mixed_amp_statistics')
        stats = statistics(model, train['core4d'], train['omomo'], Path(cfg.amp_revised_statistics_root), identity)
        install_motion_statistics(model, cfg, stats, Path(cfg.amp_revised_statistics_root))
        amp = FullBodyAMP(cfg, 'cuda:0', stats['mean'].cuda(), stats['std'].cuda())
        budget = GradientBudget(model, cfg.amp_revised_gradient_budget)
        optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        accumulator = WindowGradients(optimizer, a.batch_size) if a.batch_size > 1 else None
        orderer = MixedOrder(len(train['core4d']['pairs']), len(train['omomo']['pairs']))
        manifest = dict(version=getattr(backend,'VERSION','mix_motion_v1'), created=now(), from_scratch=True,
            motion_checkpoint_loaded=None, amp_checkpoint_loaded=None,
            contact=contact, epochs=a.epochs, physical_fps=model.motion_fps,
            core_frames_unchanged=True, omomo_resampling='30fps stride2 to physical15fps',
            model_version=MODEL_VERSION, model_class=model_class,
            training_stage=cfg.training_stage, cache_roots=dict(core4d=str(a.core_cache.resolve()), omomo=str(a.omomo_cache.resolve())),
            cache_identity=identity, train_windows=identity['windows'],
            calibration_windows={k: len(v['pairs']) for k, v in calibration.items()},
            omomo_validation_limit=a.validation_omomo_windows,
            validate_every=validate_every, motion_batch_size=a.batch_size, window_workers=a.worker,
            constraints=dict(direct=sorted(DIRECT), gt_rollout=sorted(ROLLOUT), pred_rollout=sorted(PRED),
                omitted_only_when_partner_missing=sorted(PAIR_ONLY)),
            amp='all body joints1:21; fresh discriminator; real clips both datasets; selected actor only OMOMO',
            sampling_steps=8, gradient_steps=1, schedule='complete8_v35_per_dataset_counter',
            epoch_policy='all_core_windows_plus_equal_omomo_updates; shuffled_continuous_omomo_coverage',
            actor_policy='alternate_slot_on_every_omomo_window_exposure; no_absent_actor_targets',
            postprocessing=False, cma=False, status='training', quality_approved=False)
        if backend is not None:
            manifest.update(backend.training_manifest())
            manifest['expected_core_cache'] = str(a.core_cache.resolve())
            manifest['contact_cache_policy'] = 'Pred cache matched to the selected MIX touch checkpoint by SHA-256'
        manifest['selection_policy'] = 'lowest finite validation selection_score'
        manifest['base_learning_rate'] = cfg.lr
        if manifest.get('from_scratch'):
            manifest['optimizer_initialization'] = f'AdamW; base lr {cfg.lr:g}; 5 epoch warmup, then cosine'
        write_json(out/'run_manifest.json', manifest)
        write_json(out/'model_config.json', vars(cfg))
        implementation = out/'implementation'
        implementation.mkdir(exist_ok=True)
        source_files = [p for package in ('mix','model','preprocessing','utils') for p in (SOURCE_ROOT/package).rglob('*.py')]
        source_files.extend(sorted((SOURCE_ROOT/'mix/compatibility').glob('*.json')))
        source_files.append(SOURCE_ROOT/'configs/motion_base.json')
        for source in source_files:
            target = implementation/source.relative_to(SOURCE_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        write_json(out/'implementation_hashes.json', {str(path.relative_to(SOURCE_ROOT)): sha256(path) for path in source_files})
        watch = ('out.linear.weight', 'plan_head.weight', 'root_residual_v23.weight', 'event_book_head.events.weight', 'root_state_correction.weight', 'joint_sparse_spatial.weight')
        watch += tuple(getattr(backend,'WATCH',()))
        initial = {n: v.detach().cpu().clone() for n, v in model.named_parameters() if n in watch}
        disc_initial = {n: v.detach().cpu().clone() for n, v in amp.discriminator.named_parameters()}
        start_epoch, resume_index, resume_order, resume_sums, resume_counts = 0, 0, None, {}, {}
        if a.resume:
            saved = unpack_checkpoint(torch.load(out/'latest.pkl', map_location='cpu', weights_only=False))
            if a.batch_size != saved['training_manifest'].get('motion_batch_size', 1):
                raise ValueError('Resume with the original motion batch size')
            if saved['training_manifest']['cache_identity'] != identity:
                raise ValueError('Cannot resume with changed cache identity')
            model.load_state_dict(saved['model_state_dict'])
            optimizer.load_state_dict(saved['optimizer_state_dict'])
            if accumulator is not None:
                accumulator.load_state_dict(saved['window_gradients'])
            amp.discriminator.load_state_dict(saved['amp_discriminator_state_dict'])
            amp.optimizer.load_state_dict(saved['amp_optimizer_state_dict'])
            state = saved['mixed_order_state']
            for key in ('omomo_order', 'cursor', 'visits', 'source_steps'):
                setattr(orderer, key, state[key])
            orderer.generator.set_state(state['generator'])
            step, history = saved['global_step'], saved['history']
            best = saved.get('best_candidate_loss', saved['best_loss'])
            # Restore a snapshot if the process stopped just after writing latest.
            scored = [row for row in history if row.get('calibration')]
            selected = next((row['epoch'] for row in scored if row['calibration']['selection_score'] == best), None)
            if saved['epoch_completed'] and selected == saved['epoch'] + 1:
                snapshot(out/'latest.pkl', out/'best.pkl')
            elif 'best_candidate_loss' in saved and best < saved['best_loss']:
                snapshot(out/'best_candidate.pkl', out/'best.pkl')
            if saved['epoch_completed']:
                periodic_snapshot(out/'latest.pkl', saved['epoch'] + 1)
            start_epoch = saved['epoch']+int(saved['epoch_completed'])
            if not saved['epoch_completed']:
                resume_index, resume_order = saved['batch'], saved['epoch_order']
                resume_sums, resume_counts = saved['epoch_loss_sums'], saved['epoch_loss_counts']
            torch.set_rng_state(saved['rng']['torch'])
            torch.cuda.set_rng_state_all(saved['rng']['cuda'])
            np.random.set_state(saved['rng']['numpy'])
            random.setstate(saved['rng']['python'])
            previous_manifest = saved['training_manifest']
            if a.validate_every is None:
                validate_every = previous_manifest.get('validate_every', validate_every)
            manifest['validate_every'] = validate_every
            if 'latest_validation' in previous_manifest:
                manifest['latest_validation'] = previous_manifest['latest_validation']
            manifest['created'] = previous_manifest.get('created', manifest['created'])
            manifest['motion_checkpoint_loaded'] = str(out/'latest.pkl')
            manifest['amp_checkpoint_loaded'] = str(out/'latest.pkl')
            manifest['resume'] = dict(time=now(), global_step=step,
                epoch_index=saved['epoch'], batch=saved['batch'],
                optimizer_restored=True, amp_optimizer_restored=True,
                sampler_and_rng_restored=True)
            transitions = list(previous_manifest.get('objective_transitions', []))
            old_policy = previous_manifest.get('support_loss_policy')
            new_policy = manifest.get('support_loss_policy')
            if old_policy != new_policy:
                transitions.append(dict(global_step=step, epoch_index=start_epoch,
                    batch=resume_index, old_policy=old_policy, new_policy=new_policy,
                    partial_epoch_loss_means_mix_policies=bool(resume_index)))
            old_foot_policy = previous_manifest.get('foot_stability_loss_policy')
            new_foot_policy = manifest.get('foot_stability_loss_policy')
            if old_foot_policy != new_foot_policy:
                transitions.append(dict(global_step=step, epoch_index=start_epoch,
                    batch=resume_index, policy_name='foot_stability_loss_policy',
                    old_policy=old_foot_policy, new_policy=new_foot_policy,
                    partial_epoch_loss_means_mix_policies=bool(resume_index)))
            manifest['objective_transitions'] = transitions
            write_json(out/'run_manifest.json', manifest)
        arm_prior = Path(cfg.natural_arm_prior_path).read_bytes()
        def save(epoch, index, order, sums, counts, approved=False):
            atomic_save(pack_checkpoint(dict(model_version=MODEL_VERSION, model_class=model_class,
                num_people=2, epoch=epoch, epoch_completed=index == len(order), batch=index, global_step=step,
                model_config=vars(cfg), model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                window_gradients=accumulator.state_dict() if accumulator is not None else None,
                amp_discriminator_state_dict=amp.discriminator.state_dict(), amp_optimizer_state_dict=amp.optimizer.state_dict(),
                amp_format='double_fullbody_12_48_v12', amp_updates=int(amp.discriminator.updates),
                gait_template_bank=model.gt_gait_template_bank, arm_prior=arm_prior, contact=contact, training_stage=cfg.training_stage,
                from_scratch=manifest['from_scratch'], smoke=bool(a.preflight), quality_approved=bool(approved), training_manifest=manifest,
                history=history, best_loss=best, epoch_order=order,
                epoch_loss_sums=sums, epoch_loss_counts=counts, mixed_order_state=orderer.state(),
                rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(), numpy=np.random.get_state(), python=random.getstate()))), out/'latest.pkl')
        invocation_start_step = step
        timings = []
        seen_slots, seen_branches = set(), dict(core4d=set(), omomo=set())
        for epoch in range(start_epoch, a.epochs):
            # A short continuation must not compress the original cosine
            # schedule into its stopping epoch and silently reduce LR to zero.
            schedule_epochs = getattr(cfg, 'lr_schedule_epochs', a.epochs)
            lr = cfg.lr*(epoch+1)/5 if epoch < 5 else 1e-6+(cfg.lr-1e-6)*.5*(1+math.cos(math.pi*(epoch-5)/max(1, schedule_epochs-6)))
            for group in optimizer.param_groups:
                group['lr'] = lr
            order = resume_order if resume_order is not None else orderer.epoch()
            if a.preflight:
                # Cover both slots and every schedule branch deterministically.
                # Formal runs retain the ordinary complete-dataset sampler.
                order = []
                for local in range((a.preflight+1)//2):
                    order.extend((('core4d', local % len(train['core4d']['pairs']), None),
                                  ('omomo', local % len(train['omomo']['pairs']), local % 2)))
            sums, counts = resume_sums, resume_counts
            epoch_start = time.monotonic()
            for index, pair in enumerate(load_windows(train, order[resume_index:], a.worker), resume_index):
                source, item, actor = order[index]
                tick = time.monotonic()
                data = to_device(pair)
                schedule_key = source if backend is None else backend.schedule_key(source,actor)
                local_step = orderer.source_steps.get(schedule_key,0)
                logged, norm, gradients = update_fn(model, amp, budget, accumulator or optimizer, data,
                    epoch, local_step, actor)
                if accumulator is not None and index + 1 == len(order):
                    accumulator.flush()
                if schedule_key != source:
                    orderer.source_steps[schedule_key] = local_step+1
                orderer.source_steps[source] += 1
                step += 1
                seconds = time.monotonic()-tick
                timings.append(dict(source=source, seconds=seconds, frames=int(data['frame_valid'][0].sum())))
                if actor is not None:
                    seen_slots.add(actor)
                for name in ('supervised', 'gt_rollout', 'pred_rollout'):
                    if logged.get('schedule_'+name):
                        seen_branches[source].add(name)
                for key, value in logged.items():
                    name = source+'/'+key
                    sums[name] = sums.get(name, 0.)+value
                    counts[name] = counts.get(name, 0)+1
                status('training', epoch=epoch+1, epoch_index=epoch, epochs=a.epochs,
                    batch=index+1, batches=len(order), dataset=source, supervised_actor=actor,
                    source_id=train[source]['rows'][item]['source_id'], seconds_per_batch=seconds,
                    epoch_elapsed_seconds=time.monotonic()-epoch_start, gradient_norm=norm,
                    gradient_norms=gradients, amp_updates=int(amp.discriminator.updates), last_losses=logged)
                if (step == 1 or step % 50 == 0) and index+1 < len(order) or (a.preflight and step >= a.preflight):
                    save(epoch, index+1, order, sums, counts)
                if a.stop_after_updates and step-invocation_start_step >= a.stop_after_updates:
                    save(epoch,index+1,order,sums,counts)
                    status('short_test_complete',epoch=epoch+1,batch=index+1,updates_this_invocation=step-invocation_start_step)
                    return
                if a.preflight and step >= a.preflight:
                    changes = {n: float((dict(model.named_parameters())[n].detach().cpu()-v).abs().max()) for n, v in initial.items()}
                    disc = max(float((v.detach().cpu()-disc_initial[n]).abs().max()) for n, v in amp.discriminator.named_parameters())
                    required = {'supervised', 'gt_rollout', 'pred_rollout'}
                    passed = all(v > 0 for v in changes.values()) and disc > 0 and seen_slots == {0, 1} and all(v == required for v in seen_branches.values())
                    report = dict(passed=passed, parameter_changes=changes, discriminator_max_change=disc,
                        observed_slots=sorted(seen_slots), branches={k: sorted(v) for k, v in seen_branches.items()},
                        timing_samples=timings, estimated_training_epoch_seconds=sum(np.mean([r['seconds'] for r in timings if r['source'] == source])*len(train['core4d']['pairs']) for source in train),
                        validation_in_estimate=False, model_from_scratch=True)
                    core_full_count = len(train['core4d']['pairs'].base['pairs'])
                    report['full_core_window_count'] = core_full_count
                    report['projected_full_mixed_training_epoch_seconds'] = sum(
                        np.mean([r['seconds'] for r in timings if r['source'] == source])*core_full_count
                        for source in train)
                    report['timing_caveat'] = 'Short implementation probe, includes first CUDA warmup; concurrent jobs and full calibration not accounted for'
                    if passed:
                        small = {source: dict(pairs=[cache['pairs'][0]], rows=[cache['rows'][0]])
                                 for source, cache in calibration.items()}
                        tick = time.monotonic()
                        probe_validation = validate_fn(model, small['core4d'], small['omomo'], 20, 1)
                        write_json(out/'preflight_validation.json', probe_validation)
                        report['validation_smoke_seconds'] = time.monotonic()-tick
                        report['validation_smoke_executed'] = True
                    write_json(out/'preflight.json', report)
                    if not passed:
                        raise RuntimeError('MIX complete-constraint preflight failed')
                    status('preflight_complete', **report)
                    return
            train_seconds = time.monotonic()-epoch_start
            validated = (epoch+1) % validate_every == 0 or epoch+1 == a.epochs
            calibration_summary, validation_seconds = None, 0.
            approved = is_best = False
            if validated:
                status('validation', epoch=epoch+1, train_seconds=train_seconds)
                tick = time.monotonic()
                result = validate_fn(model, calibration['core4d'], calibration['omomo'], 20, a.validation_omomo_windows)
                validation_seconds = time.monotonic()-tick
                write_json(out/f'validation_{epoch:03d}.json', result)
                calibration_summary = result['summary']
                score, approved = calibration_summary['selection_score'], calibration_summary['quality_approved']
                if not math.isfinite(score):
                    raise ValueError(f'Nonfinite motion validation score at epoch {epoch+1}')
                is_best = score < best
                if is_best:
                    best = score
                manifest['latest_validation'] = dict(epoch=epoch+1, selection_score=score, quality_approved=bool(approved))
            manifest['quality_approved'] = bool(approved)
            write_json(out/'run_manifest.json', manifest)
            history.append(dict(epoch=epoch+1, epoch_index=epoch, learning_rate=lr,
                support_loss_policy=manifest.get('support_loss_policy'),
                objective_transitions=[v for v in manifest.get('objective_transitions', [])
                                       if v['epoch_index'] == epoch],
                train_seconds=train_seconds, validation_seconds=validation_seconds,
                seconds=time.monotonic()-epoch_start, train={k: v/counts[k] for k, v in sums.items()}, calibration=calibration_summary))
            write_json(out/'training_history.json', history)
            save(epoch, len(order), order, sums, counts, approved)
            if is_best:
                snapshot(out/'latest.pkl', out/'best.pkl')
            periodic_snapshot(out/'latest.pkl', epoch+1)
            status('epoch_complete', epoch=epoch+1, train_seconds=train_seconds, validated=validated,
                validation_seconds=validation_seconds, total_seconds=time.monotonic()-epoch_start)
            resume_index, resume_order, resume_sums, resume_counts = 0, None, {}, {}
        manifest.update(status='complete', completed=now())
        write_json(out/'run_manifest.json', manifest)
        status('complete', epochs=a.epochs)
    except BaseException as error:
        status('failed', error=repr(error))
        raise


if __name__ == '__main__':
    from mix.motion import train_adjacent
    main(backend=train_adjacent)
