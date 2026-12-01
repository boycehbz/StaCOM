FIELDS = ('collision_grid', 'collision_lo', 'collision_hi', 'collision_scale',
          'collision_watertight')

PREFIX = 'training_body_'

class _BodyView:
    def __init__(self, model):
        self.model = model
        self.object_penetration_vertices = model.training_body_collision_vertices

    def __getattr__(self, name):
        return getattr(self.model, name)

def training_body_collision_loss(model, x, data, t=None, vertices=None):
    from mix.motion.gait import interaction_losses
    original = interaction_losses._original_training_body_collision_loss
    if not hasattr(model, 'training_body_collision_vertices'):
        return original(model, x, data, t, vertices)
    fine = dict(data)
    # Fail closed: never silently train with the old grid when the new cache
    # is absent. No other loss sees this local dictionary or model view.
    for key in FIELDS:
        fine[key] = data[PREFIX + key]
    return original(_BodyView(model), x, fine, t, vertices)

def configure_model(model, config):
    from mix.motion.objectives.object_penetration import body_region_indices
    from mix.motion.gait import interaction_losses
    count = int(config.training_body_collision_points_per_region)
    if count < 1:
        raise ValueError('Body collision sample count must be positive')
    scope = getattr(config, 'training_body_collision_scope', 'all')
    if scope not in ('all', 'torso_thigh_arm', 'torso_thigh', 'torso_thigh_arm_split'):
        raise ValueError('Unknown training body collision scope')
    model.training_body_collision_topk = int(getattr(config, 'training_body_collision_topk', 1))
    model.training_body_collision_topk_gain = float(getattr(config, 'training_body_collision_topk_gain', 0.))
    model.training_body_collision_midpoint_samples = int(getattr(config, 'training_body_collision_midpoint_samples', 3))
    if model.training_body_collision_midpoint_samples not in (1,3):
        raise ValueError('Use one or three body midpoint samples')
    model.training_body_self_collision_enabled = bool(getattr(config, 'training_body_self_collision_enabled', False))
    if model.training_body_collision_topk < 1 or model.training_body_collision_topk_gain < 0:
        raise ValueError('Invalid body collision aggregation')
    ids, groups = body_region_indices(model.smpl.model, count,
                                model.object_penetration_wrist_exclusion_radius_m,
                                extended=model.collision_extended if scope == 'all' else False,
                                hand_influence_max=.05 if scope == 'all' else 1e-5)
    if scope == 'torso_thigh':
        ids = ids[groups < 3]
    model.training_body_collision_torso_count = int((groups < 3).sum()) if scope == 'torso_thigh_arm_split' else 0
    model.training_body_arm_collision_ratio = float(getattr(config, 'training_body_arm_collision_ratio', 0.))
    if not 0 <= model.training_body_arm_collision_ratio <= 1:
        raise ValueError('Arm collision ratio must be in [0, 1]')
    model.register_buffer('training_body_collision_vertices', ids, persistent=False)
    if not hasattr(interaction_losses, '_original_training_body_collision_loss'):
        interaction_losses._original_training_body_collision_loss = interaction_losses.body_collision_loss
    interaction_losses.body_collision_loss = training_body_collision_loss
