import math

def init_foot_ablation(model, config):
    for name, default in (("solver_foot_anchor_weight", 150.),
                          ("solver_foot_slide_weight", .5)):
        value = float(getattr(config, name, default))
        if not math.isfinite(value) or value < 0:
            raise ValueError(name)
        setattr(model, name, value)

def add_solver_foot_cost(model, common, foot_error, slide):
    return (common + getattr(model, "solver_foot_anchor_weight", 150.) * foot_error
            + getattr(model, "solver_foot_slide_weight", .5) * slide)
