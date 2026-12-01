import torch

from torch import nn

from model.interaction import DoubleMotionModel, partner

from mix.motion.objectives.repair_losses import losses

class RepairedDoubleMotionModel(DoubleMotionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.repair_weights = dict(kwargs['config'].repair_weights)
        self.posture_loss_names += tuple('repair_'+k for k in self.repair_weights)
        self.partner_plan = nn.Linear(2*self.latent_dim, self.latent_dim)
        nn.init.zeros_(self.partner_plan.weight)
        nn.init.zeros_(self.partner_plan.bias)

    def posture_condition(self, condition, objects, data):
        # Both actors' contact conditions inform each root plan, including
        # contact onset/release. No body GT or arbitrary actor-ID embedding.
        joint = condition+objects
        mixed = self.partner_plan(torch.cat((joint, partner(joint)), -1))
        return super().posture_condition(condition+mixed, objects, data)

    def posture_losses(self, x, gt, data, t, native, target_native):
        result = super().posture_losses(x, gt, data, t, native, target_native)
        result.update(losses(self, x, native, data))
        return result
