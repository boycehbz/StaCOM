from contextlib import contextmanager

VERSION = 'double_constraint_completion_v35'

def movement_gate(logits):
    """Confidence gate: avoid accumulating slowdown on legitimate travel.

    A direct sigmoid shortens every displacement, even for probable motion.
    Fourth-power still confidence keeps the new Flow path nearly unchanged
    outside confident stops, retaining continuous gradients and no thresholds.
    """
    return 1-(-logits).sigmoid().pow(4)

def enable(model, cfg):
    if not model.coupled_generation_v23_enabled:
        raise ValueError('V35 requires the shared V23 Flow root')
    model.constraint_completion_v35_enabled = True
    cfg.constraint_completion_v35_enabled = True
    model.arm_contact_guard_scope = 'natural_arm_v18_only'
    cfg.arm_contact_guard_scope = model.arm_contact_guard_scope
    cfg.constraint_completion_version = VERSION
    cfg.constraint_completion_stop_gate = 'one_minus_still_probability_power4'

@contextmanager
def foot_projection(model):
    """Restore foot bounds inside the solver; leave raw training untouched."""
    previous = getattr(model, '_v35_postprocess_projection', False)
    model._v35_postprocess_projection = True
    try:
        yield
    finally:
        model._v35_postprocess_projection = previous

@contextmanager
def postprocess_settings(model):
    """Explicit opt-in; never modifies saved settings or raw sample semantics."""
    values = dict(repair_v11_enabled=True, contact_priority_v19_enabled=True,
                  leg_chain_v20_enabled=True, upper_body_v21_enabled=True,
                  sampling_use_temporal_guidance=True)
    previous = {k: getattr(model,k) for k in values}
    try:
        for k,v in values.items():setattr(model,k,v)
        with foot_projection(model):yield
    finally:
        for k,v in previous.items():setattr(model,k,v)

def sample_postprocessed(model, data, steps=None, seed=42):
    """Full historical inference chain, using the new shared root predictor.

    Includes temporal guidance, bounded feet, SO(3) smoothing, closed_loop,
    V11/V19/V20/V21, floor repair and blocking final foot/leg/body/support audits.
    CMA is used only when the caller explicitly supplies physics_refiner.
    """
    from model.terminal_state import TerminalDoubleMotionModel
    from mix.motion.checkpoint_io import inference
    if 'conditioning_contact_points' in data:
        source=inference(data)
        source.update({k:v for k,v in data.items() if k.startswith(('collision_','training_body_collision_')) or k in ('object_mesh_path','physics_refiner')})
        data=source
    was_training=model.training
    model.eval()
    try:
        with postprocess_settings(model):
            return TerminalDoubleMotionModel.sample(model,data,steps=steps,seed=seed)
    finally:model.train(was_training)

def audit_final(model, motion, data):
    """Collect every final gate; one failure must not hide the other checks."""
    from utils.foot_geometry import metrics
    from mix.motion.pair.ground_contact import sole_heights,summarize
    from mix.motion.refinement.leg_chain import audit as leg
    from mix.motion.refinement.upper_body import audit as upper
    from mix.motion.pair.continuity import audit as continuity
    from mix.motion.refinement.board_support import audit as support
    foot=metrics(motion,data['frame_valid'],model.foot_pose_center,model.foot_pose_radius)
    floor=summarize(sole_heights(model,motion,data)[0],data['frame_valid'])
    report=dict(foot=dict(foot,passed=foot['outside_rate']==0),
        ground=dict(actors_feet=floor,passed=all(r['penetration_max_m']<=.0005 for r in floor)),
        leg=leg(model,motion,data),upper=upper(model,motion,data),
        continuity=continuity(motion,data['frame_valid'],model.motion_fps),
        solid_support=support(model,motion,data,model.last_v11_phase))
    report['failed_checks']=[k for k,v in report.items() if not v['passed']]
    report['passed']=not report['failed_checks']
    return report
