import torch

import torch.nn.functional as F

def enabled(model):
    cfg = getattr(model, 'joint_sparse_plan_settings', {})
    return bool(cfg.get('root_vertical_plan_v2', False) and
                cfg.get('root_vertical_plan_v2_active', True))

@torch.no_grad()
def inputs(model, data):
    from mix.motion.gait.toe_heel_integrated import segments
    root = model.last_motion_plan['position'].detach()
    obj = data['obj_pose'][..., :3, 3].detach()
    valid = data['frame_valid'].bool()
    out = root.new_zeros(*valid.shape, 13)
    fps = model.motion_fps
    for b, a, z in segments(valid):
        for offset, path in ((0, root), (6, obj)):
            p = path[b, a:z]
            n = len(p)
            # Short symmetric smoothing avoids classifying per-frame root noise.
            y = torch.stack([p[max(0,i-1):min(n,i+2),1].mean() for i in range(n)])
            dy = torch.zeros_like(y)
            speed = torch.zeros_like(y)
            if n > 1:
                dy[:-1] = (y[1:]-y[:-1])*fps; dy[-1] = dy[-2]
                speed[:-1] = (p[1:,[0,2]]-p[:-1,[0,2]]).norm(dim=-1)*fps
                speed[-1] = speed[-2]
            i = torch.arange(n, device=p.device)
            short = (i+round(.2*fps)).clamp_max(n-1)
            long = (i+round(.5*fps)).clamp_max(n-1)
            out[b,a:z,offset:offset+6] = torch.stack((y-y[0], dy,
                y[short]-y, y[long]-y, speed,
                (p[long][:,[0,2]]-p[:,[0,2]]).norm(dim=-1)), -1)
        out[b,a:z,12] = root[b,a:z,1]-obj[b,a:z,1]
    return out

def selected_overlap(model, table, mask, valid):
    """Actual selected intervals pay overlap; lowering probability cannot pay it.

    Continuous interval intersection gives exact timing gradients at boundaries.
    Count is supervised separately; its probability is deliberately absent here.
    """
    live = mask.bool() & valid.bool()
    total = table['start'].sum()*0
    for b in range(len(live)):
        x = F.pad(live[b].to(torch.int8), (1,1))
        change = x[1:]-x[:-1]
        for a,z in zip(torch.where(change==1)[0], torch.where(change==-1)[0]):
            intersection = (torch.minimum(table['end'][b],z.to(table['end']))
                            -torch.maximum(table['start'][b],a.to(table['start']))).clamp_min(0)
            total = total+(intersection*table['active'][b].detach()).sum()
    cost = total/live.sum().clamp_min(1)
    model.last_root_vertical_stance_metrics = dict(frames=int(live.sum()),
        loss=float(cost.detach()), swing_probability=float(cost.detach()),
        metric_kind='selected_event_interval_overlap_not_probability')
    return cost

def supervision(model, plan, target, valid):
    zero = plan['book']['raw'].sum()*0
    if not enabled(model):
        return zero, zero
    from mix.motion.gait.event_book import schedule
    state = zero
    if model.joint_sparse_plan_settings.get('root_vertical_no_step_enabled', True):
        phase = target['_root_vertical_phase']
        labels = torch.where(phase<0, 1, torch.where(phase>0, 2, 0)).long()
        logits = plan['book']['vertical_logits']
        ce = F.cross_entropy(logits.transpose(1,2), labels, reduction='none')
        costs = []
        for c in range(3):
            weight = ((labels==c)&valid.bool()).to(ce)
            if weight.any(): costs.append((ce*weight).sum()/weight.sum())
        state = torch.stack(costs).mean() if costs else zero
    from mix.motion.gait import actual_stance_timing
    if actual_stance_timing.enabled(model):
        actual_target=actual_stance_timing.teacher(plan,target,valid)
        return state,actual_stance_timing.timing_loss(plan,actual_target,valid)
    matched = schedule(plan['book'], valid.shape[1], target['count'])
    active = matched['active'].detach()
    # Separately teach the duration and support gaps; no whole-span stretching.
    duration = matched['end']-matched['start']
    teacher_duration = target['end']-target['start']
    uncensored = active*(1-target['censored'].amax(-1))
    robust = lambda a,b: F.smooth_l1_loss(a/8., b/8., beta=.5, reduction='none')
    timing = (robust(duration, teacher_duration)*uncensored).sum()/uncensored.sum().clamp_min(1)
    gaps = torch.cat((matched['start'][:,:1], matched['start'][:,1:]-matched['end'][:,:-1]),-1)
    gt_gaps = torch.cat((target['start'][:,:1], target['start'][:,1:]-target['end'][:,:-1]),-1)
    gap_valid = active*(1-target['censored'][...,0])
    timing = timing+(robust(gaps,gt_gaps)*gap_valid).sum()/gap_valid.sum().clamp_min(1)
    # Check the actual selected schedule too, including off-screen evasion.
    table = plan['book_table']
    n = valid.sum(-1)[:,None].to(duration)
    spill = F.relu(-table['start'])+F.relu(table['end']-n)
    timing = timing+(spill/8.*table['active'].detach()).sum()/table['active'].sum().clamp_min(1)
    return state, timing
