def enabled(model):
    return getattr(model, 'v3_plan_authority_settings', {}).get('leg_postprocess', True)

def guidance(model, correction):
    if enabled(model):
        return correction
    from mix.motion.gait.walk_revised import phase_mask
    return correction * phase_mask(correction)
