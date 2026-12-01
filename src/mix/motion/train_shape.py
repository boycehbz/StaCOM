"""Fresh MIX training with supervised identity shape and neutral generation shape."""
import sys

from mix.motion import train_flatfoot as base

VERSION = 'mix_round4_shape_v49_from_scratch'
WATCH, schedule_key, update, validate = base.WATCH, base.schedule_key, base.update, base.validate


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    model.shape_identity_loss_enabled = True
    model.canonical_neutral_shape = True
    cfg.shape_identity_loss_enabled = True
    cfg.canonical_neutral_shape = True
    cfg.shape_v48_implementation = 'conditioned_before_shared_root_v2'
    model.root_continuity_v49_enabled = True
    cfg.root_continuity_v49_enabled = True
    cfg.training_stage = VERSION
    return model, cfg, contact


def training_manifest():
    value = base.training_manifest()
    value.update(version=VERSION, shape_identity_loss='masked actor-specific SmoothL1, beta scale 0.5, weight 10',
        generated_shape_policy='identity-conditioned at every Flow endpoint before root/geometry; default neutral beta=0',
        training_shape_policy='teacher identity fixed in all branches; unconstrained shape head separately supervised; no geometry shortcut through shape',
        shape_rationale='shape identity is not conditioned at inference; canonical neutral avoids out-of-distribution beta and preserves normal SMPL-X proportions',
        inherited_constraints='active V47 support constraints (all-frame foot-turn loss retired), V43 task transfer, AMP, support and sampling guidance')
    value['additional_losses'] = [*value['additional_losses'], 'v48_shape_identity_loss']
    value['root_guidance_v49'] = 'continuous bounded corrections; 6cm cumulative guide budget; no stale endpoint root attraction'
    return value


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
