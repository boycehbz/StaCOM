import torch

from torch.nn import functional as F

from mix.motion.support_guidance import segments

from mix.motion.objectives.raw_constraints import robust

from mix.motion.gait.locomotion import world_points

EXTRA = ('v49_planner_failure_loss', 'v49_support_segment_loss', 'v49_root_support_loss')

def actor_foot_mean(value, mask):
    count = mask.sum(1)
    means = (value*mask).sum(1)/count.clamp_min(1)
    active = count > 0
    return (means*active).sum()/active.sum().clamp_min(1)

def planner_failure_loss(plan, state, data):
    valid = data['frame_valid']
    teacher_stance = data['v2_teacher_stance']
    world = state['world'].detach()
    feet = world[:, :, [7, 8]]
    # Weight existing immutable clock labels by their geometric execution
    # error. Both stance and swing classes are normalized separately per foot.
    slip = torch.diff(feet[..., [0, 2]], dim=1).norm(dim=-1)
    slip = F.pad(slip, (0, 0, 1, 0))
    low_swing = F.relu(.035-state['sole'].detach())/.035
    error = torch.where(teacher_stance > .5, slip/.02, low_swing).clamp(0, 2)
    probability = plan['soft_state'][..., 0].clamp(1e-4, 1-1e-4)
    bce = F.binary_cross_entropy(probability, teacher_stance, reduction='none')
    terms = []
    for target in (teacher_stance, 1-teacher_stance):
        terms.append(actor_foot_mean(bce*(1+error), target*valid[..., None]))
    count = data['event_target_count'].long()
    count_loss = F.cross_entropy(plan['book']['count_logits'], count, reduction='none')
    difficulty = (error*valid[..., None]).sum((1, 2))/(2*valid.sum(1)).clamp_min(1)
    return .5*torch.stack(terms).mean()+.25*(count_loss*(1+difficulty)).mean()

def execution_losses(state, data, predicted_stance):
    valid = data['frame_valid']
    stance = data['v2_teacher_stance']*predicted_stance.detach()*valid[..., None]
    foot = state['world'][:, :, [7, 8]][..., [0, 2]]
    groups = []
    for b in range(len(valid)):
        for h in (0, 1):
            costs = []
            for s, e in segments((stance[b, :, h] > .5).detach().cpu().numpy()):
                if e-s < 3:
                    continue
                path = foot[b, s:e, h]
                offset = (path-path[:1]).norm(dim=-1)
                travel = torch.diff(path, dim=0).norm(dim=-1).sum()
                net = (path[-1]-path[0]).norm()
                costs.append(robust(offset/.05).mean()
                    +robust(F.relu(offset.max()-.18)/.05)
                    +.25*robust(F.relu(travel-net-.04)/.05))
            if costs:
                groups.append(torch.stack(costs).mean())
    support = .5*torch.stack(groups).mean() if groups else foot.sum()*0
    # Give the ROOT a gradient too: penalize excessive pelvis/stance-foot
    # separation relative to observed feasible support, with a 12cm allowance.
    truth = world_points(data['native_joints'], data).detach()
    relative = foot-state['world'][:, :, 0, None, [0, 2]]
    teacher = truth[:, :, [7, 8]][..., [0, 2]]-truth[:, :, 0, None, [0, 2]]
    separation = F.relu((relative-teacher).norm(dim=-1)-.12)
    root = actor_foot_mean(robust(separation/.08), stance)
    return support, root

def losses(model, state, data, target):
    plan = getattr(model, 'last_proposed_plan_v49', model.last_gait_plan)
    planner = planner_failure_loss(plan, state, data)
    support, root = execution_losses(state, data, target['stance'])
    return dict(zip(EXTRA, (planner, support, root)))
