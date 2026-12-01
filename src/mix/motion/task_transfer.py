import torch

from torch.nn import functional as F

from mix.paths import training_cache
from utils.io import sha256, write_json

from mix.motion.objectives.raw_constraints import robust

from mix.motion.gait.locomotion import world_points

BANK = training_cache('motion')/'omomo_task_clips/bank.pt'

LENGTH = 24

FPS = 15.

SCALES = (.12, .35, .35, .35, .35, .25, .20, .25, .25,
          .06, .06, .35, .35, .30, .30, .30, .30, .30, .30)

CONDITION_SCALES = (.30, .30, .25, .35, .45, .50)

RELAX = ('raw35_leg_local_loss', 'raw35_torso_pose_loss', 'raw35_bend_coordination_loss')

def difference(x):
    return torch.cat((torch.zeros_like(x[:, :1]), torch.diff(x, dim=1)), 1)*FPS

def floor_value(data, like):
    floor = torch.as_tensor(data.get('ground_height', 0.), device=like.device, dtype=like.dtype)
    if floor.ndim == 1:
        floor = floor[:, None]
    return torch.broadcast_to(floor, like.shape[:2])

def bend(a, b):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1).clamp_min(1e-7), (a*b).sum(-1))

def body_features(world, data):
    """Morphology-normalized coordination; no global XZ location/heading."""
    root = world[:, :, 0]
    leg = ((world[:, :, [1, 2]]-world[:, :, [4, 5]]).norm(dim=-1)
           +(world[:, :, [4, 5]]-world[:, :, [7, 8]]).norm(dim=-1)).mean(-1).detach().clamp_min(.4)
    right = world[:, :, 2]-world[:, :, 1]
    right = torch.stack((right[..., 0], torch.zeros_like(right[..., 0]), right[..., 2]), -1)
    right = F.normalize(right, dim=-1, eps=1e-6)
    up = torch.zeros_like(right); up[..., 1] = 1
    forward = torch.cross(right, up, dim=-1)
    torso = F.normalize(world[:, :, 12]-root, dim=-1)
    thigh = world[:, :, [4, 5]]-world[:, :, [1, 2]]
    shin = world[:, :, [7, 8]]-world[:, :, [4, 5]]
    knees = bend(thigh, shin)
    hips = bend(-torso[:, :, None].expand_as(thigh), thigh)
    pitch = torch.atan2((torso*forward).sum(-1), torso[..., 1])
    roll = torch.asin((torso*right).sum(-1).clamp(-.999, .999))
    # SMPL-X kinematic ankle/foot joints exist in both immutable GT caches
    # and the sparse training decoder; vertex-derived extra markers do not.
    foot = .5*(world[:, :, [7, 8]]+world[:, :, [10, 11]])
    gap = (foot[:, :, 1]-foot[:, :, 0])/leg[..., None]
    height = (foot[..., 1]-floor_value(data, root)[..., None])/leg[..., None]
    elbows = bend(world[:, :, [18, 19]]-world[:, :, [16, 17]], world[:, :, [20, 21]]-world[:, :, [18, 19]])
    wrist = (world[:, :, [20, 21]]-root[:, :, None])/leg[..., None, None]
    local = torch.stack(((wrist*right[:, :, None]).sum(-1), wrist[..., 1],
                         (wrist*forward[:, :, None]).sum(-1)), -1)
    values = torch.cat((((root[..., 1]-floor_value(data, root))/leg)[..., None],
                        knees, hips, pitch[..., None], roll[..., None],
                        (gap*right).sum(-1, keepdim=True), (gap*forward).sum(-1, keepdim=True),
                        height, elbows, local.flatten(-2)), -1)
    return values, leg

@torch.no_grad()
def task_features(data, world, leg):
    active = data.get('conditioning_contact_valid', data['contact_valid']).reshape(*leg.shape, 2)
    points = world_points(data.get('conditioning_contact_points', data['contact_points']).reshape(*leg.shape, 2, 3), data)
    floor = floor_value(data, leg)
    obj = data['obj_pose'][..., :3, 3]
    count = active.sum(-1)
    target_height = ((points[..., 1]-floor[..., None])*active).sum(-1)/count.clamp_min(1)
    target_height = torch.where(count > 0, target_height, obj[..., 1]-floor)
    velocity = difference(obj)
    root = world[:, :, 0]
    distance = (obj-root)[..., [0, 2]].norm(dim=-1)
    # One/two hands are deliberately not identified: transfer task geometry,
    # not a single-actor grasp side or the partner's choreography.
    return torch.stack((target_height/leg, (obj[..., 1]-floor)/leg,
                        velocity[..., 1]/leg, velocity[..., [0, 2]].norm(dim=-1)/leg,
                        distance/leg, count/2), -1)

def descriptor(clip):
    return clip.reshape(*clip.shape[:-2], 4, LENGTH//4, clip.shape[-1]).mean(-2).flatten(-2)

def stage(condition):
    contact = condition[..., 5].mean(-1)
    vy = condition[..., 2].mean(-1)
    if float(contact) < .2:
        return 'approach_or_free'
    if float(vy) < -.06:
        return 'lowering'
    if float(vy) > .06:
        return 'lifting'
    return 'carry_or_hold'

class TaskClipPrior:
    def __init__(self, path=BANK, device='cuda:0', saved=None):
        saved = torch.load(path, map_location='cpu', weights_only=False) if saved is None else saved
        self.features = saved['features'].to(device)
        self.conditions = saved['conditions'].to(device)
        self.records = saved['records']
        self.scales = self.features.new_tensor(SCALES)
        self.condition_scales = self.features.new_tensor(CONDITION_SCALES)
        self.descriptors = descriptor(self.conditions/self.condition_scales)
        self.last = {}

    def loss(self, world, data):
        feature, leg = body_features(world, data)
        condition = task_features(data, world.detach(), leg)
        total, actor_losses, details, eligible = world.sum()*0, [], [], 0
        for actor in range(len(world)):
            n = int(data['frame_valid'][actor].sum())
            costs = []
            # Deterministic stratified clips: no RNG use, matched control RNG.
            starts = list(range(0, max(0, n-LENGTH+1), LENGTH))
            if n >= LENGTH and not starts:
                starts = [0]
            for start in starts:
                eligible += 1
                c = condition[actor, start:start+LENGTH]
                query = descriptor(c/self.condition_scales)
                distances = (self.descriptors-query).square().mean(-1)
                d, ids = distances.topk(min(16, len(distances)), largest=False)
                # Bound condition mismatch; a missing OMOMO task cannot create
                # an arbitrary target. Conditions are detached from optimization.
                good = d < 1.0
                if not good.any():
                    continue
                ids, d = ids[good], d[good]
                f = feature[actor, start:start+LENGTH]
                teachers = self.features[ids]
                pose = robust((f[None]-teachers)/self.scales).mean((-1, -2))
                delta = robust((torch.diff(f, dim=0)[None]-torch.diff(teachers, dim=1))/(self.scales*.25)).mean((-1, -2))
                # Select a complete mode, not an averaged pose across examples.
                chosen = (pose.detach()+.3*delta.detach()+.25*d).argmin()
                confidence = (1-d[chosen]).clamp(0, 1)
                costs.append(confidence*(pose[chosen]+.3*delta[chosen]))
                bank_id = int(ids[chosen])
                details.append(dict(actor=actor, start=start, bank_id=bank_id,
                                    condition_distance=float(d[chosen]), confidence=float(confidence),
                                    stage=stage(c), source=self.records[bank_id]))
            if costs:
                actor_losses.append(torch.stack(costs).mean())
        if actor_losses:
            total = torch.stack(actor_losses).mean()
        self.last = dict(eligible_clips=eligible, matched_clips=len(details),
                         coverage=len(details)/max(eligible, 1), matches=details)
        return 12*total
