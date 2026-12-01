import torch

from mix.motion.stability import smooth

class RootCorrection:
    def __init__(self, guide, valid):
        self.guide = guide
        self.valid = valid
        gate = guide.constraint_mask.any(-1).to(valid)*valid
        self.gate = smooth(gate[..., None], width=9, valid=valid)
        if not hasattr(guide, 'root_correction_spent_v49'):
            guide.root_correction_spent_v49 = valid.new_zeros(len(valid), 1, 1)
        # Reserve adjustment room for the later, more accurate Flow endpoints.
        self.remaining = (.06-guide.root_correction_spent_v49).clamp(0, .02)

    def apply(self, variable):
        # Only horizontal placement changes here. Preserve the existing
        # vertical floor correction and its separate 12cm bound.
        unit = smooth(torch.tanh(variable/.04), width=9, valid=self.valid)
        xz = unit[..., [0, 2]] * self.remaining * self.gate
        y = variable[..., 1:2]
        return torch.cat((xz[..., :1], y, xz[..., 1:]), -1)*self.valid[..., None]

    @torch.no_grad()
    def commit(self, correction):
        used = correction[..., [0, 2]].abs().amax((1, 2), keepdim=True)
        self.guide.root_correction_spent_v49 += used
        self.guide.root_correction_calls_v49 = getattr(self.guide, 'root_correction_calls_v49', 0)+1
