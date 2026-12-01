"""Fresh cached MIX training with role-relative horizontal root prediction."""
import sys

from mix.motion import train_adjacent as base
from mix.motion.relative_stance import RelativeStance

VERSION = 'role_relative_stance_endpoint'
VALIDATE_EVERY = base.VALIDATE_EVERY
schedule_key, update, validate, prepare_cache = base.schedule_key, base.update, base.validate, base.prepare_cache
WATCH = (*base.WATCH, 'relative_stance.layers.4.weight')


def setup(output, epochs, contact_checkpoint):
    model, cfg, contact = base.setup(output, epochs, contact_checkpoint)
    model.relative_stance = RelativeStance().to(model.global_mean.device)
    cfg.relative_stance_enabled = True
    cfg.relative_stance_endpoint = model.relative_stance_endpoint = True
    cfg.training_stage = VERSION
    return model, cfg, contact


def training_manifest():
    manifest = base.training_manifest()
    manifest.update(version=VERSION, training_stage=VERSION, relative_stance_enabled=True,
                    relative_stance_endpoint=True, relative_stance_teacher='online directional targets on Pred rollout')
    manifest['additional_losses'] = [*manifest['additional_losses'], 'relative_stance_loss']
    return manifest


if __name__ == '__main__':
    from mix.motion.train import main
    main(backend=sys.modules[__name__])
