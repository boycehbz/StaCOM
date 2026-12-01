from dataclasses import dataclass, asdict

import math

import torch

from torch import nn

import torch.nn.functional as F

NAMES = ('step_event_prediction', 'step_event_execution')

DEMAND_DIM = 26

FEEDBACK_DIM = 16

@dataclass(frozen=True)
class Settings:
    prediction_weight: float = 1.
    execution_weight: float = 1.
    count_weight: float = .25
    support_weight: float = .15
    solver_weight: float = .5
    feedback: bool = True
    residual_gain: float = .1
    responsibility_weight: float = 0.

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError('Invalid trajectory step setting')

def yaw_axes(rotation):
    f = rotation[..., :, 2].detach().clone()
    f[..., 1] = 0
    f = F.normalize(f, dim=-1, eps=1e-6)
    up = torch.zeros_like(f); up[..., 1] = 1
    right = torch.cross(up, f, dim=-1)
    return torch.stack((right, up, f), -1)

def local_xz(vector, axes):
    return torch.einsum('...ji,...j->...i', axes, vector)[..., [0, 2]]

def path_features(position, rotation, valid, fps):
    """12 metric features per path: velocity, horizons, path and displacement.

    Object and predicted root both use the predicted body heading. Paths use
    sums of adjacent distances; a return trip cannot cancel its travelled path.
    Invalid gaps terminate all horizons and path accumulation.
    """
    from mix.motion.gait.toe_heel_integrated import segments
    out = position.new_zeros(*position.shape[:2], 12)
    axes = yaw_axes(rotation)
    for b,a,z in segments(valid):
        p = position[b,a:z]; ax = axes[b,a:z]; n = len(p)
        if n < 2: continue
        delta = torch.cat((p[1:]-p[:-1], p[-1:]-p[-2:-1]), 0)
        speed = local_xz(delta, ax)*fps
        future = []
        idx = torch.arange(n, device=p.device)
        for seconds in (.2, .5, 1.):
            end = (idx+round(seconds*fps)).clamp_max(n-1)
            future.append(local_xz(p[end]-p, ax))
        distances = (p[1:]-p[:-1])[..., [0,2]].norm(dim=-1)
        cumulative = torch.cat((distances.new_zeros(1), distances.cumsum(0)))
        remain = cumulative[-1]-cumulative
        to_end = local_xz(p[-1]-p, ax).norm(dim=-1)
        out[b,a:z] = torch.cat((speed, *future, cumulative[:,None], remain[:,None],
                               to_end[:,None], (idx/fps)[:,None]), -1)
    return out

def demand(model, data):
    plan = model.last_motion_plan
    root = plan['position'].detach(); rot = plan['rotation'].detach()
    obj = data['obj_pose'][..., :3, 3].detach()
    mask = data['frame_valid'].to(root)
    turn=root.new_zeros(*mask.shape,2)
    from mix.motion.gait.toe_heel_integrated import segments
    forward=yaw_axes(rot)[...,:,2]
    for b,a,z in segments(mask):
        idx=torch.arange(a,z,device=root.device)
        for k,seconds in enumerate((.5,1.)):
            end=(idx+round(seconds*model.motion_fps)).clamp_max(z-1)
            f=forward[b,idx];g=forward[b,end]
            turn[b,a:z,k]=torch.atan2(f[:,2]*g[:,0]-f[:,0]*g[:,2],(f*g).sum(-1))
    return torch.cat((path_features(root, rot, mask, model.motion_fps),
                      path_features(obj, rot, mask, model.motion_fps),turn), -1)

class EventHead(nn.Module):
    def __init__(self, dim, architecture='dilated_conv_v1'):
        super().__init__()
        self.architecture=architecture
        self.feature = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,128), nn.SiLU())
        self.metric = nn.Linear(DEMAND_DIM+FEEDBACK_DIM,128)
        self.temporal = nn.ModuleList([nn.Sequential(nn.Conv1d(128,128,5,padding=2*d,dilation=d),
                                                    nn.SiLU(),nn.Conv1d(128,128,1)) for d in (1,2,4)])
        if architecture=='global_transformer_v1':
            from mix.motion.gait.global_gait import GlobalGaitEncoder
            self.temporal=GlobalGaitEncoder()
        elif architecture!='dilated_conv_v1':
            raise ValueError('Unknown gait architecture: '+architecture)
        self.out = nn.Linear(128,7)
        nn.init.normal_(self.out.weight,std=.001); nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[[2,5]] = -1.
            self.out.bias[6] = 1.
        self.condition = nn.Linear(DEMAND_DIM+FEEDBACK_DIM,dim)
        nn.init.zeros_(self.condition.weight); nn.init.zeros_(self.condition.bias)
        self.leg = nn.Linear(7,48)
        nn.init.zeros_(self.leg.weight); nn.init.zeros_(self.leg.bias)
        self.event_condition = nn.Linear(7,dim)
        nn.init.zeros_(self.event_condition.weight);nn.init.zeros_(self.event_condition.bias)

    def forward(self, features, metric, valid):
        h = (self.feature(features)+self.metric(metric))*valid[...,None]
        if self.architecture=='global_transformer_v1':
            h=self.temporal(h,valid)
        else:
            h=h.transpose(1,2)
            for block in self.temporal: h=(h+block(h))*valid[:,None]
            h=h.transpose(1,2)
        raw=self.out(h)
        side=raw[...,:6].reshape(*valid.shape,2,3)
        return dict(landing_offset=side[...,:2]*.5,
                    time_to_land=F.softplus(side[...,2])+.0333333333,
                    remaining_steps=F.softplus(raw[...,6]),event_raw=raw)

def init(model,config):
    model.trajectory_step_enabled=bool(getattr(config,'trajectory_step_enabled',False))
    if not model.trajectory_step_enabled:return
    if not model.step_gt_enabled:raise ValueError('Event plan requires step_gt supervision')
    model.trajectory_step_settings=Settings(**getattr(config,'trajectory_step_settings',{}))
    model.trajectory_step_head=EventHead(model.latent_dim+9,getattr(config,'gait_planner_architecture','dilated_conv_v1'))
    model.locomotion_loss_names += NAMES
    if model.trajectory_step_settings.responsibility_weight:
        model.locomotion_loss_names += ('step_planner_responsibility',)

def predict(model,features,data,feedback=None):
    valid=data['frame_valid'].to(features)
    request=demand(model,data)
    if feedback is None:feedback=features.new_zeros(*valid.shape,FEEDBACK_DIM)
    metric=torch.cat((request,feedback.detach()),-1)
    head=model.trajectory_step_head
    if model.trajectory_step_settings.responsibility_weight:
        model._planner_responsibility_inputs=(features.detach(),metric.detach())
    event=head(features,metric,valid)
    plan=model.learned_gait_head(features+head.condition(metric)+head.event_condition(event['event_raw']),valid)
    plan.update(event)
    plan['trajectory_demand']=request
    plan['execution_feedback']=feedback.detach()
    return plan

@torch.no_grad()
def feedback(model,xhat,data,t):
    from utils.body import native_from_motion
    from mix.motion.gait.locomotion import world_points
    n=native_from_motion(model,xhat.detach(),vertices=False)[1]
    w=world_points(n,data)
    foot=w[:,:,[60,61,62,63,64,65]].reshape(*w.shape[:2],2,3,3)
    center=foot.mean(-2)
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=w.device,dtype=w.dtype)
    if floor.ndim==1:floor=floor[:,None]
    floor=torch.broadcast_to(floor,w.shape[:2])
    heights=foot[...,1]-floor[...,None,None]
    axes=yaw_axes(model.last_motion_plan['rotation'])
    offset=local_xz(center-w[:,:,:1],axes[:,:,None].expand(-1,-1,2,-1,-1))
    speed=torch.zeros_like(center)
    speed[:,1:]=(center[:,1:]-center[:,:-1])*model.motion_fps
    speed[:,:1]=speed[:,1:2]
    support=torch.sigmoid((.025-heights.amin(-1))/.01)*torch.sigmoid((.2-speed[...,[0,2]].norm(dim=-1))/.08)
    # Physical feedback is observed, not differentiated: geometry losses have
    # their own live leg path, so changing shape/root cannot fake feedback.
    feature=torch.cat((heights,offset,speed[...,1:2],support[...,None]),-1).flatten(-2)
    confidence=(1-.5*t).view(-1,1,1).expand(*w.shape[:2],1)
    flag=torch.ones_like(confidence)
    return torch.cat((feature.clamp(-5,5)*confidence,confidence,flag),-1)*data['frame_valid'][...,None]

def events(labels,valid):
    """Existing label events; omit partial starts/ends and invalid spans."""
    from mix.motion.gait.toe_heel_integrated import segments
    found=[]
    for b,a,z in segments(valid):
        for side in (0,1):
            seq=labels[b,a:z,side].detach().cpu().tolist()
            i=0
            while i<len(seq):
                if seq[i]==0:i+=1;continue
                j=i+1
                while j<len(seq) and seq[j]!=0:j+=1
                phase=seq[i:j]
                if i>0 and j<len(seq) and phase[0]==1 and phase[-1]==2:
                    found.append((b,a+i,a+j,side))
                i=j
    return sorted(found,key=lambda e:(e[0],e[1],e[3]))

def targets(world,rotation,labels,valid,fps,sole=None):
    """Detached event answers; no dependence on prediction or generated height."""
    world=world.detach();axes=yaw_axes(rotation.detach())
    feet=world[:,:,[60,61,62,63,64,65]].reshape(*world.shape[:2],2,3,3).mean(-2)
    rows=[]
    offsets=feet.new_zeros(*valid.shape,2,2);time=feet.new_zeros(*valid.shape,2)
    mask=feet.new_zeros(*valid.shape,2);remaining=feet.new_zeros(valid.shape)
    for b,a,z,s in events(labels,valid):
        # State event count shares the existing teacher; geometry quality is
        # a separate mask and must not invent a contradictory count target.
        remaining[b,:z]+=valid[b,:z]
        # Event-labelled touchdown alone is not proof of physical landing.
        if sole is not None and (float(sole[b,z,s])>.035 or float(sole[b,a,1-s])>.035):continue
        ids=torch.arange(a,z+1,device=feet.device)
        delta=feet[b,z,s]-feet[b,a:z+1,1-s]
        offsets[b,a:z+1,s]=local_xz(delta,axes[b,a:z+1])
        time[b,a:z+1,s]=(z-ids)/fps
        mask[b,a:z+1,s]=1
        rows.append((b,a,z,s))
    return dict(offset=offsets,time=time,mask=mask,remaining=remaining,events=rows,feet=feet)

def robust(x,scale):
    return F.smooth_l1_loss(x/scale,torch.zeros_like(x),beta=.5,reduction='none')

def mean(x,mask):
    while x.ndim>mask.ndim:x=x.mean(-1)
    return (x*mask).sum()/mask.sum().clamp_min(1)

def execution(world,sole,rotation,target,valid,fps,plan=None,support_weight=.15):
    feet=world[:,:,[60,61,62,63,64,65]].reshape(*world.shape[:2],2,3,3).mean(-2)
    axes=yaw_axes(rotation);zero=world.sum()*0
    landing=zero;ground=zero;support=zero;agreement=zero
    for b,a,z,s in target['events']:
        actual=local_xz(feet[b,z,s]-feet[b,a,1-s],axes[b,a])
        # GT answer always remains: shrinking the predicted goal cannot evade.
        goal=target['offset'][b,a,s].detach()
        landing=landing+robust(actual-goal,.06).mean()
        if plan is not None:
            agreement=agreement+robust(actual-plan['landing_offset'][b,a,s].detach(),.08).mean()
        ground=ground+robust(F.relu(sole[b,z,s].abs()-.01),.025)
        drift=(feet[b,a:z+1,1-s]-feet[b,a,1-s].detach())[...,[0,2]]
        support=support+robust(drift,.04).mean()
    n=max(1,len(target['events']))
    return (landing+ground+support_weight*support+.1*agreement)/n

def losses(model,x,data,world,truth,rotation,gt_rotation,sole):
    from mix.motion.gait.step_gt import teacher_states
    from mix.motion.gait.root_step_stance import points
    from mix.motion.gait.toe_heel_integrated import segments
    plan=model.last_gait_plan;valid=data['frame_valid'].to(x);s=model.trajectory_step_settings
    labels=torch.zeros(*valid.shape,2,dtype=torch.long,device=x.device)
    for b,a,z in segments(valid):
        labels[b,a:z]=teacher_states(points(truth[b,a:z])[...,1],model.motion_fps,exclusive=True)
    target=targets(truth,gt_rotation,labels,valid,model.motion_fps,data.get('gt_sole_height'))
    prediction=mean(robust(plan['landing_offset']-target['offset'],.08),target['mask'])
    prediction=prediction+.5*mean(robust(plan['time_to_land']-target['time'],.25),target['mask'])
    prediction=prediction+s.count_weight*mean(robust(plan['remaining_steps']-target['remaining'],2.),valid)
    # Count the head's completed commands against the new remaining-step
    # target: its scalar prediction cannot be an unused auxiliary branch.
    from mix.motion.gait.gait_head_repair import cycle_statistics
    from mix.motion.gait.exclusive_gait import nine_probability
    count=cycle_statistics(plan['soft_state'],valid,nine_probability(plan['joint_probability']))[:,:2].sum(-1)
    teacher=F.one_hot(labels,3).to(x)
    requested=cycle_statistics(teacher,valid)[:,:2].sum(-1).detach()
    prediction=prediction+s.count_weight*robust(count-requested,2.).mean()
    actual=execution(world,sole,rotation,target,valid,model.motion_fps,plan,s.support_weight)
    model.last_step_event_diagnostics=dict(valid_GT_events=len(target['events']),
        predicted_remaining=float(plan['remaining_steps'][:,0].detach().mean()),
        GT_remaining=float(requested.mean()),prediction=float(prediction.detach()),execution=float(actual.detach()))
    result=dict(step_event_prediction_loss=s.prediction_weight*prediction,
                step_event_execution_loss=s.execution_weight*actual)
    if s.responsibility_weight:
        from mix.motion.gait.planner_responsibility import loss as responsibility
        result['step_planner_responsibility_loss']=s.responsibility_weight*responsibility(
            model,data,world,truth,sole,labels,target,valid)
    return result

def solver_terms(model,world,sole,data,reference_world):
    """GT-free landing goal/ground check, only in the existing feet phase."""
    plan=model.last_gait_plan;phase=plan['state'].detach().argmax(-1)
    valid=data['frame_valid'].to(world);cost=world.new_zeros(valid.shape)
    axes=yaw_axes(model.last_motion_plan['rotation'])
    feet=world[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    ref=reference_world.detach()[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    for b,a,z,s in events(phase,valid):
        actual=local_xz(feet[b,z,s]-ref[b,a,1-s],axes[b,a])
        cost[b,z]+=robust(actual-plan['landing_offset'][b,a,s].detach(),.08).mean()
        cost[b,z]+=robust(F.relu(sole[b,z,s].abs()-.01),.025)
    return model.trajectory_step_settings.solver_weight*cost
