"""Bilateral state supervision without a prescribed step clock.

GT states supervise this classifier only; all-frame leg geometry teaching
remains independent. Statistics compare each clip with itself, so standing
clips may stand indefinitely and stepping clips cannot choose all-ground.
"""
from dataclasses import dataclass
from functools import lru_cache
import torch
import torch.nn.functional as F
from mix.motion.gait import learned_gait as g


@dataclass(frozen=True)
class Settings:
    occupancy: float = 1.
    transition: float = .5
    exchange: float = 1.
    execution: float = .25
    complete_cycles: float = 1.
    complete_alternations: float = 1.
    execution_selection_gradient: bool = True
    execution_markerwise: bool = False
    execution_teacher_reference: bool = False
    exclusive_states: bool = False
    continuous_events: bool = False
    continuous_events_version: int = 1
    event_weight: float = .5
    short_state_weight: float = 0.
    path_consistency_weight: float = 0.


def joint_probability(p):
    return (p[..., 0, :, None]*p[..., 1, None, :]).flatten(-2)


@lru_cache(maxsize=8)
def _cycle_kernel(device, dtype):
    # States: 3 left phases x 3 right phases x 3 last-completed-side values.
    # Accumulators: left cycles, right cycles, opposite-side exchanges.
    size=30
    kernel=torch.zeros((9,size,size),dtype=dtype)
    for left in range(3):
        for right in range(3):
            for memory in range(3):
                old=(left*3+right)*3+memory
                for a in range(3):
                    for b in range(3):
                        next_left=a if a!=2 or left else 0
                        next_right=b if b!=2 or right else 0
                        land_left=left==2 and a==0
                        land_right=right==2 and b==0
                        next_memory=(1 if land_left else 2) if land_left!=land_right else memory
                        new=(next_left*3+next_right)*3+next_memory
                        kernel[a*3+b,old,new]=1
                        kernel[a*3+b,old,27]=int(land_left)
                        kernel[a*3+b,old,28]=int(land_right)
                        kernel[a*3+b,old,29]=int((land_left and not land_right and memory==2) or
                                                              (land_right and not land_left and memory==1))
    return kernel.to(device=device)


def cycle_statistics(p, valid, joint=None):
    """Count rise->lower->land and left/right handoffs, with no timing rule.

    This is a differentiable *loss counter*, never an inference state machine.
    Each foot remembers whether rise and subsequent lowering have occurred;
    the last landed side is remembered to distinguish repeated same-foot steps.
    Parallel matrix products evaluate the expectation over soft predictions.
    For one-hot inputs this is the exact discrete count.
    """
    size=30
    kernel=_cycle_kernel(p.device,p.dtype)
    joint=joint_probability(p) if joint is None else joint
    transitions=torch.einsum('btk,kij->btij',joint,kernel)
    transitions[...,27,27]=1;transitions[...,28,28]=1;transitions[...,29,29]=1
    eye=torch.eye(size,device=p.device,dtype=p.dtype)
    transitions=transitions*valid[...,None,None]+eye*(1-valid[...,None,None])
    while transitions.shape[1]>1:
        if transitions.shape[1]%2:
            transitions=torch.cat((transitions,eye.expand(len(p),1,size,size)),1)
        transitions=transitions[:,::2]@transitions[:,1::2]
    return transitions[:,0,0,27:]


def prediction_terms(logits, labels, valid, settings=None):
    """B,T,2,3 logits; all valid frames, no phase alignment or timers."""
    s = settings or Settings()
    if s.exclusive_states:
        from mix.motion.gait.exclusive_gait import prediction_terms as exclusive_terms
        return exclusive_terms(logits, labels, valid, s)
    p = logits.softmax(-1)
    target = F.one_hot(labels, 3).to(p).detach()
    valid = valid.to(p)
    mask = valid[..., None, None]
    logp = logits.log_softmax(-1)
    # Equal mean CE per present class. A dominant grounded class cannot
    # drown out the less frequent rising/lowering classes.
    counts = (target*mask).sum((0, 1, 2))
    class_cost = -(target*mask*logp).sum((0, 1, 2))/counts.clamp_min(1)
    present = counts > 0
    classification = (class_cost*present).sum()/present.sum().clamp_min(1)
    hard = F.one_hot(p.argmax(-1), 3).to(p)
    straight = hard+p-p.detach()
    joint_target = joint_probability(target)
    length = valid.sum(1).clamp_min(1)
    occupancy = logits.sum()*0
    transition = logits.sum()*0
    exchange = logits.sum()*0
    cycles = logits.sum()*0
    alternations = logits.sum()*0
    target_count=cycle_statistics(target,valid).detach()
    for decisions, strength in ((straight, 1.), (p, .25)):
        joint = joint_probability(decisions)
        actual = (joint*valid[..., None]).sum(1)/length[:, None]
        expected = (joint_target*valid[..., None]).sum(1)/length[:, None]
        occupancy = occupancy+strength*((actual-expected)/.15).square().mean()
        # A swing on one side is a handoff only when the other foot supports.
        def sides(q):
            return torch.stack(((1-q[..., 0, 0])*q[..., 1, 0],
                                (1-q[..., 1, 0])*q[..., 0, 0]), -1)
        actual_sides, target_sides = sides(decisions), sides(target)
        transitions = []
        exchanges = []
        for lag in (3, 6, 12, 24):
            if logits.shape[1] <= lag:
                continue
            pair = valid[:, :-lag]*valid[:, lag:]
            denominator = pair.sum(1).clamp_min(1)
            def matrix(q):
                return torch.einsum('btsi,btsj,bt->bsij', q[:, :-lag], q[:, lag:], pair)/denominator[:, None, None, None]
            transitions.append(((matrix(decisions)-matrix(target))/.1).square().mean())
            actual = (actual_sides[:, :-lag]*actual_sides[:, lag:].flip(-1)*pair[..., None]).sum(1)/denominator[:, None]
            expected = (target_sides[:, :-lag]*target_sides[:, lag:].flip(-1)*pair[..., None]).sum(1)/denominator[:, None]
            exchanges.append(((actual-expected)/.1).square().mean())
        if transitions:
            transition = transition+strength*torch.stack(transitions).mean()
            exchange = exchange+strength*torch.stack(exchanges).mean()
        count=cycle_statistics(decisions,valid)
        cycles=cycles+strength*((count[:,:2]-target_count[:,:2])/2).square().mean()
        alternations=alternations+strength*((count[:,2]-target_count[:,2])/2).square().mean()
    total = (classification+s.occupancy*occupancy+s.transition*transition+s.exchange*exchange+
             s.complete_cycles*cycles+s.complete_alternations*alternations)
    return dict(total=total, classification=classification, occupancy=occupancy,
                transition=transition, exchange=exchange, complete_cycles=cycles, complete_alternations=alternations)


def execution_cost(world_heights, gt_heights, probability, fps=30., *,
                   selection_gradient=True, markerwise=False, teacher_reference=False):
    """Supervise generated geometry, with an opt-in common GT teacher.

The teacher supplies a fixed marker baseline; generated minima never redefine
the floor. selection_gradient enables an experimental straight-through route
through the decision. Even when disabled, the head can receive geometry-path
gradients through learned_gait_leg. The caller uses leg_native to restrict the
direct output gradient to legs; shared network parameters are not isolated.
Defaults preserve the first joint pilot for checkpoint reproducibility.
teacher_reference uses continuous GT state targets on the original clock;
probability is then not a target. This resolves contradictory instructions
but is not evidence that the generator follows its own predicted states.
"""
    reference = torch.quantile(gt_heights.detach(), .1, dim=0)
    if teacher_reference:
        if markerwise:
            raise ValueError('Teacher execution reference cannot use markerwise hard clearance')
        # Same clock and same continuous state measurement as the geometry
        # teacher. Never make a mistaken predicted state a second target for
        # the legs. The head retains its separate supervised prediction loss.
        # Soft targets preserve toe-off/landing transitions; exact GT is a
        # stationary optimum, unlike hard rising/grounded cross-entropy.
        teacher_log = g.state_log_probabilities(
            gt_heights.detach(), fps, baseline=reference).log_softmax(-1).detach()
        actual_log = g.state_log_probabilities(
            world_heights, fps, baseline=reference).log_softmax(-1)
        return (teacher_log.exp()*(teacher_log-actual_log)).sum(-1).mean()
    if markerwise:
        # Average log costs AFTER checking each anatomical point. Averaging
        # heights first allowed a raised heel/ankle to excuse a grounded toe.
        relative = g.smooth(world_heights-reference[None])
        rise = relative.mean(-1)
        dh = torch.zeros_like(rise)
        if len(rise) > 1:
            dh[1:] = torch.diff(rise, dim=0)*fps
            dh[0] = dh[1]
        ground = (.025-relative)/.008
        ground_log = F.logsigmoid(ground).mean(-1)
        air_log = F.logsigmoid(-ground).mean(-1)
        actual = torch.stack((ground_log, air_log+F.logsigmoid(dh/.10),
                              air_log+F.logsigmoid(-dh/.10)), -1)
    else:
        actual = g.state_log_probabilities(world_heights, fps, baseline=reference)
    hard=F.one_hot(probability.detach().argmax(-1),3).to(actual)
    chosen=hard+probability-probability.detach() if selection_gradient else hard
    return -(chosen*actual).sum(-1).mean()
