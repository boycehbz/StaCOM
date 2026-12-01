import torch

from torch import nn

from torch.nn import functional as F

from model.sparse_planner import SparseDoubleMotionModel, SideEventBookHead

MODEL_VERSION = 'round10_double_structured_stop_v8'

def chain_distribution(emission, transition, count):
    """Exact two-state marginals and MAP sequence for each predicted length."""
    batches, events, _ = emission.shape
    active = torch.arange(events, device=count.device)[None] < count[:, None]
    alpha = [emission[:, 0]]
    for k in range(1, events):
        value = torch.logsumexp(alpha[-1][:, :, None] + transition[:, k], dim=1) + emission[:, k]
        alpha.append(torch.where(active[:, k, None], value, alpha[-1]))
    alpha = torch.stack(alpha, 1)
    logz = alpha[:, -1].logsumexp(-1)
    beta = [torch.zeros_like(emission[:, 0])]
    for k in range(events - 2, -1, -1):
        value = torch.logsumexp(transition[:, k + 1] + emission[:, k + 1, None, :] + beta[-1][:, None, :], -1)
        beta.append(torch.where(active[:, k + 1, None], value, torch.zeros_like(value)))
    beta = torch.stack(beta[::-1], 1)
    probability = (alpha + beta - logz[:, None, None]).exp()
    probability = torch.where(active[:, :, None], probability, torch.full_like(probability, .5))
    score = emission[:, 0]; pointers = []
    for k in range(1, events):
        value, pointer = (score[:, :, None] + transition[:, k]).max(1)
        score = torch.where(active[:, k, None], value + emission[:, k], score)
        pointers.append(pointer)
    side = score.argmax(-1); decoded = [side]
    for k in range(events - 1, 0, -1):
        previous = pointers[k - 1].gather(1, side[:, None])[:, 0]
        side = torch.where(active[:, k], previous, side); decoded.append(side)
    return probability, torch.stack(decoded[::-1], 1), torch.where(count > 0, logz, torch.zeros_like(logz))

def chain_nll(book, side, count):
    emission = book['side_emission']; transition = book['side_transition']
    _, _, logz = chain_distribution(emission, transition, count)
    ids = torch.arange(side.shape[1], device=side.device)[None]
    active = ids < count[:, None]
    score = (emission.gather(-1, side[..., None])[..., 0] * active).sum(-1)
    b = torch.arange(len(side), device=side.device)[:, None]
    k = torch.arange(1, side.shape[1], device=side.device)[None]
    score = score + (transition[b, k, side[:, :-1], side[:, 1:]] * active[:, 1:]).sum(-1)
    return ((logz - score) / count.clamp_min(1))[count > 0].mean() if (count > 0).any() else emission.sum() * 0

class StructuredEventHead(SideEventBookHead):
    def __init__(self, dim):
        super().__init__(dim)
        self.side_context = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.side_time_input = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,128), nn.SiLU())
        self.side_emission_head = nn.Linear(128, 2)
        self.side_transition_head = nn.Linear(256, 4)
        for layer in (self.side_emission_head, self.side_transition_head):
            nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
        # Uniform before training; the trainer estimates this on train only.
        self.side_transition_prior = nn.Parameter(torch.zeros(2, 2))

    def forward(self, *args, **kwargs):
        book = super().forward(*args, **kwargs)
        from mix.motion.gait.event_book import schedule
        features,_,valid=args[:3]
        table=schedule(book,features.shape[1])
        clock=torch.arange(features.shape[1],device=features.device,dtype=features.dtype)[None,:,None]
        middle=(table['start']+table['end'])[:,None]*.5
        width=((table['end']-table['start'])*.5).clamp_min(3)[:,None]
        attention=torch.exp(-.5*((clock-middle)/width).square())*valid[...,None]
        local=torch.einsum('btk,btd->bkd',attention,self.side_time_input(features))/attention.sum(1).clamp_min(1e-5)[...,None]
        hidden, _ = self.side_context(book['event_features']+local)
        # Initial foot is one sequence-level choice, not a per-event alternating
        # bias that competes with the new event supervision.
        emission = self.side_emission_head(hidden)
        first = F.pad(book['first_logits'][:, None], (0, 0, 0, hidden.shape[1] - 1))
        emission = emission + first
        previous = torch.cat((hidden[:, :1], hidden[:, :-1]), 1)
        transition = self.side_transition_head(torch.cat((previous, hidden), -1)).reshape(*hidden.shape[:2], 2, 2)
        transition = transition + self.side_transition_prior
        probability, sides, _ = chain_distribution(emission, transition, book['count_logits'].argmax(-1))
        book.update(side_emission=emission, side_transition=transition,
                    side_logits=probability.clamp_min(1e-8).log(), side_decoded=sides)
        return book

def gated_root_position(position, movement, valid):
    """Gate horizontal displacement, preserving height/bending independently."""
    increments = torch.diff(position[..., [0, 2]], dim=1)
    gate = (movement[:, 1:] + movement[:, :-1]) * .5
    gate = gate * valid[:, 1:] * valid[:, :-1]
    horizontal = torch.cat((position[:, :1, [0, 2]],
        position[:, :1, [0, 2]] + torch.cumsum(increments * gate[..., None], dim=1)), 1)
    return torch.stack((horizontal[..., 0], position[..., 1], horizontal[..., 1]), -1)

class StructuredDoubleMotionModel(SparseDoubleMotionModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.absolute_ground_enabled=bool(getattr(kwargs['config'],'absolute_ground_enabled',False))
        self.raw_constraints_v22_enabled=bool(getattr(kwargs['config'],'raw_constraints_v22_enabled',False))
        self.coupled_generation_v23_enabled=bool(getattr(kwargs['config'],'coupled_generation_v23_enabled',False))
        self.training_schedule_v26=getattr(kwargs['config'],'training_schedule_v26','legacy')
        self.coupled_generation_v23_stride=int(getattr(kwargs['config'],'coupled_generation_v23_stride',4))
        self.raw_constraints_v22_weights=dict(getattr(kwargs['config'],'raw_constraints_v22_weights',{}))
        self.raw22_rollout_steps=int(getattr(kwargs['config'],'raw22_rollout_steps',20))
        self.raw22_gradient_steps=int(getattr(kwargs['config'],'raw22_gradient_steps',3))
        self.training_rollout_steps_v27=int(getattr(kwargs['config'],'training_rollout_steps_v27',self.raw22_rollout_steps))
        self.training_gradient_steps_v27=int(getattr(kwargs['config'],'training_gradient_steps_v27',self.raw22_gradient_steps))
        self.posture_v12_enabled=bool(getattr(kwargs['config'],'posture_v12_enabled',False))
        self.posture_v12_weights=dict(getattr(kwargs['config'],'posture_v12_weights',{}))
        self.repair_v11_enabled=bool(getattr(kwargs['config'],'repair_v11_enabled',False))
        # V20 is a separately auditable postprocessing trial. Enable explicitly
        # until contact regression checks pass beyond the diagnostic examples.
        self.leg_chain_v20_enabled=bool(getattr(kwargs['config'],'leg_chain_v20_enabled',False))
        self.upper_body_v21_enabled=bool(getattr(kwargs['config'],'upper_body_v21_enabled',False))
        self.diagnostic_temporal_smoothing_sigma_frames=float(getattr(kwargs['config'],'diagnostic_temporal_smoothing_sigma_frames',0.))
        self.diagnostic_contact_retention=bool(getattr(kwargs['config'],'diagnostic_contact_retention',False))
        old = self.event_book_head
        self.event_book_head = StructuredEventHead(self.latent_dim + 9)
        result = self.event_book_head.load_state_dict(old.state_dict(), strict=False)
        if result.unexpected_keys: raise ValueError(result.unexpected_keys)
        self.root_state_input = nn.Sequential(nn.LayerNorm(self.latent_dim + 17), nn.Linear(self.latent_dim + 17, 128), nn.SiLU())
        self.root_state_memory = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.root_state_correction = nn.Linear(256, 9)
        self.root_state_moving = nn.Linear(256, 1)
        self.root_state_contact = nn.Linear(256, 2)
        nn.init.zeros_(self.root_state_correction.weight); nn.init.zeros_(self.root_state_correction.bias)
        nn.init.zeros_(self.root_state_moving.weight); nn.init.constant_(self.root_state_moving.bias, 4.)
        from mix.motion.pair.natural_arm import install
        install(self, kwargs['config'])
        self.natural_arm_v18_refine=bool(getattr(kwargs['config'],'natural_arm_v18_refine',False))
        self.arm_contact_gradient_protection=bool(getattr(kwargs['config'],'arm_contact_gradient_protection',True))
        self.constraint_completion_v35_enabled=bool(getattr(kwargs['config'],'constraint_completion_v35_enabled',False))
        self.arm_contact_guard_scope=getattr(kwargs['config'],'arm_contact_guard_scope','expanded_v22')
        self.contact_priority_v19_enabled=bool(getattr(kwargs['config'],'contact_priority_v19_enabled',False))
        self.contact_priority_v19_iterations=int(getattr(kwargs['config'],'contact_priority_v19_iterations',80))
        self.body_standing_v24_enabled=bool(getattr(kwargs['config'],'body_standing_v24_enabled',False))
        if self.coupled_generation_v23_enabled:
            from mix.motion.pair.coupled_generation import install
            install(self)
        if getattr(kwargs['config'], 'root_workspace_v34_enabled', False):
            from mix.motion.pair.root_workspace import enable as enable_root_workspace
            enable_root_workspace(self, kwargs['config'], kwargs['config'].root_workspace_v34_weight)

    def constrain_motion(self, x):
        if getattr(self, 'raw_constraints_v22_enabled', False) and not getattr(self, '_v35_postprocess_projection', False):
            return x
        return super().constrain_motion(x)

    def _predict_velocity(self,x,data,t):
        original=super()._predict_velocity(x,data,t)
        if not self.coupled_generation_v23_enabled:return original
        from mix.motion.pair.coupled_generation import velocity,proposed_root
        self._v23_shared_root_override=proposed_root(self,x,data,t,original)
        try:
            coordinated=super()._predict_velocity(x,data,t)
            return velocity(self,x,data,t,coordinated)
        finally:
            self._v23_shared_root_override=None

    def rotations(self, x):
        if getattr(self, 'raw_constraints_v22_enabled', False) and not getattr(self, '_v35_postprocess_projection', False):
            from utils.foot_geometry import raw_rotations
            return raw_rotations(x)
        return super().rotations(x)

    @torch.no_grad()
    def sample(self, data, steps=None, seed=None):
        if self.raw_constraints_v22_enabled:
            if self.repair_v11_enabled:
                return self.sample_postprocessed(data,steps=steps,seed=42 if seed is None else seed)
            from mix.motion.pair.raw_validation import sample
            from mix.motion.checkpoint_io import inference
            if 'conditioning_contact_points' in data:
                data = inference(data)
            return sample(self,data,steps or self.raw22_rollout_steps,1000 if seed is None else seed)
        return super().sample(data,steps=steps,seed=seed)

    def forward(self,data):
        if self.training and self.posture_v12_enabled:
            from mix.motion.objectives.posture_constraints import forward
            return forward(self,data)
        if self.training and self.absolute_ground_enabled:
            from mix.motion.pair.forward_contact import forward
            return forward(self,data)
        return super().forward(data)

    def sample_postprocessed(self,data,steps=None,seed=42):
        from mix.motion.objectives.constraint_completion import sample_postprocessed
        return sample_postprocessed(self,data,steps=steps,seed=seed)

    def posture_condition(self, condition, objects, data):
        result = super().posture_condition(condition, objects, data)
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix
        valid = data['frame_valid'].to(condition); lengths = valid.sum(1).long()
        if not torch.equal(valid.bool(), torch.arange(valid.shape[1], device=valid.device)[None] < lengths[:, None]):
            raise ValueError('Split invalid frame gaps before root state planning')
        plan = self.last_motion_plan; frame = data['motion_frame']
        object_position = data['obj_pose'][..., :3, 3]
        origin = frame[:, :1, :3, 3]
        object_velocity = F.pad(torch.diff(object_position, dim=1), (0, 0, 1, 0)) * self.motion_fps
        points = data['contact_points'].reshape(*valid.shape, 2, 3)
        contact = data['contact_valid'].reshape(*valid.shape, 2).to(condition)
        # Contact inputs are already translated into the fixed motion frame;
        # object_pose remains world-space. Restore the shared origin once.
        world_points=points+frame[...,None,:3,3]
        relative_points = ((world_points - object_position[:, :, None]) * contact[..., None]).flatten(-2)
        features = torch.cat((object_position - origin, object_velocity, relative_points, contact,
                              plan['position'].detach() - object_position), -1)
        hidden = self.root_state_input(torch.cat((condition + objects, features), -1))
        packed = pack_padded_sequence(hidden, lengths.cpu(), batch_first=True, enforce_sorted=False)
        encoded, _ = self.root_state_memory(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=valid.shape[1])
        correction = self.root_state_correction(encoded) * valid[..., None]
        moving_logits = self.root_state_moving(encoded)[..., 0]
        direct = plan['position'] + correction[..., :3]
        position = gated_root_position(direct, moving_logits.sigmoid(), valid)
        if self.coupled_generation_v23_enabled:
            from mix.motion.pair.coupled_generation import shared_root
            position=shared_root(self,position,encoded,valid,moving_logits)
        rotation6d = plan['rotation6d'] + correction[..., 3:]
        rotation = rotation_6d_to_matrix(rotation6d.reshape(-1, 6)).reshape(*valid.shape, 3, 3)
        def embedding(p, r):
            local = torch.einsum('btji,btj->bti', frame[..., :3, :3], p - frame[..., :3, 3])
            rr = frame[..., :3, :3].transpose(-1, -2) @ r
            return self.plan_project(torch.cat((local, matrix_to_rotation_6d(rr)), -1).detach()) * valid[..., None]
        old = embedding(plan['position'], plan['rotation']); new = embedding(position, rotation)
        self.last_motion_plan = dict(plan, position=position, rotation=rotation, rotation6d=rotation6d,
            direct_position=direct, moving_logits=moving_logits, release_logits=self.root_state_contact(encoded))
        return result[0] - old + new, result[1] - old + new
