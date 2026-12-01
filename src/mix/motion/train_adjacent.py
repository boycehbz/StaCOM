"""Fresh cached MIX training using support and leg supervision with adjacent landing guidance."""
import sys
from mix.motion import train_support_lean as base

VERSION = 'mix_round9_v61_progress_v62_adjacent_from_scratch'
VALIDATE_EVERY = 5
WATCH, schedule_key, update, validate, prepare_cache = (
    base.WATCH, base.schedule_key, base.update, base.validate, base.prepare_cache)


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    for name, value in dict(leg_progress_v61=True,sampling_adjacent_v62=True,
                            sampling_object_avoidance=False,
                            object_relative_root_supervision=False).items():
        setattr(model,name,value)
        setattr(cfg,name,value)
    cfg.lr = 1e-4
    cfg.training_stage = VERSION
    cfg.mix_v2 = dict(model.mix_v2, sampling_guidance=True, guidance_iterations=24,
                      guidance_final_iterations=192)
    model.mix_v2 = dict(cfg.mix_v2)
    return model, cfg, contact


def training_manifest():
    m = base.training_manifest()
    for key in ('sampling_recovery','guide_body_clearance_weight','regional_guard_mean_floor_m',
                'regional_guard_peak_floor_m','same_budget_control','accepted_short_test'):
        m.pop(key, None)
    m['additional_losses'] += ['v56_swing_clearance_loss','v57_support_lean_loss','v57_support_trend_loss',
                               'v57_planted_plane_loss','v61_root_foot_progress_loss','v61_leg_pose_loss']
    return dict(m,version=VERSION,from_scratch=True,fresh_training_run=True,parent=None,
        motion_checkpoint_loaded=None,amp_checkpoint_loaded=None,base_learning_rate=1e-4,
        reason_for_lr='fresh model; five-epoch warmup then cosine',sampling_guidance_version='adjacent_landing_guidance',
        root_guidance_v49='complete-flow 2cm per node / 6cm total; no object escape',
        future_descent_and_stance_avoidance=False,sampling_object_avoidance=False,
        sampling_adjacent_v62=True, leg_progress_v61='pred rollout, existing geometry, leg pose channels only; joint training from epoch 1',
        object_relative_root_supervision=False,
        training_guidance=False,sampling_guidance_enabled=True,postprocessing=False,cma=False)


if __name__=='__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
