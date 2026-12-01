import torch

from mix.motion.contact_support import geometry, reduce_channels, robust

from mix.motion.drift import DriftGuide

from mix.motion.feasible import body_pair_depth

class ContactGaitGuide(DriftGuide):
    object_avoidance = False

    def object_depth(self, state):
        return None

    @torch.no_grad()
    def initialize(self, model, reference, data):
        super().initialize(model, reference, data)
        self.paired = model.mix_actor is None
        self.escape_depth = torch.zeros_like(data['frame_valid'])
        if self.paired:
            world = geometry(model, reference, data)['world']
            self.escape_depth = body_pair_depth(world).amax((-1, -2)).repeat_interleave(2, 0)

    def loss(self, state, valid, original, stance):
        cost = super().loss(state, valid, original, stance)
        if self.paired:
            depth = body_pair_depth(state['world']).amax((-1, -2)).repeat_interleave(2, 0)
            cost += 6 * reduce_channels(robust(depth / .03), valid)
        return cost

    def metadata(self):
        return dict(super().metadata(), object_avoidance=False, object_guard='disabled',
                    foot_anchor_avoidance=False, object_recovery=False,
                    object_feedback_guard=False, body_pair_guard=self.paired)
