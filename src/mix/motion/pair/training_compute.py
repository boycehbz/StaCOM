VERSION = 'double_training_compute_v27'

def settings(steps=20, gradient_steps=3):
    if type(steps) is not int or type(gradient_steps) is not int:
        raise ValueError('Integration budgets must be integers')
    if not 1 <= gradient_steps <= steps:
        raise ValueError('Require 1 <= gradient steps <= integration steps')
    return dict(version=VERSION, training_sampling_steps=steps,
                training_gradient_steps=gradient_steps, validation_sampling_steps=20,
                inference_steps_changed=False, loss_weights_changed=False,
                equivalent_to_20_3=(steps, gradient_steps) == (20, 3))

def configure(model, cfg, steps=20, gradient_steps=3):
    settings(steps, gradient_steps)
    for key, value in (('training_rollout_steps_v27', steps),
                       ('training_gradient_steps_v27', gradient_steps)):
        setattr(model, key, value)
        setattr(cfg, key, value)

def budget(model):
    steps = getattr(model, 'training_rollout_steps_v27', model.raw22_rollout_steps)
    gradient_steps = getattr(model, 'training_gradient_steps_v27', model.raw22_gradient_steps)
    settings(steps, gradient_steps)
    return steps, gradient_steps
