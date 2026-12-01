"""Condition-only learned bilateral gait plan; no procedural step clock.

Three logits per foot: planted, rising, lowering. No centimetre or landing
regression outputs. Actual motion geometry supplies independent execution,
sliding, airborne jitter and per-sequence double-support occupancy checks.
"""
from dataclasses import dataclass,asdict
import math
import torch
from torch import nn
import torch.nn.functional as F
from mix.motion.gait.root_step_stance import points,high_frequency,intervals
from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS,leg_native
from mix.motion.gait.locomotion import world_points
NAMES=('gait_prediction','gait_execution','gait_morphology','gait_physical_support','gait_activity','gait_foot_jitter')

@dataclass(frozen=True)
class Settings:
    alignment_band:int=12
    prediction_weight:float=4.
    execution_weight:float=4.
    morphology_weight:float=1.
    support_weight:float=2.
    activity_weight:float=3.
    jitter_weight:float=.2
    residual_gain:float=.1
    occupancy_weight:float=2.
    occupancy_tolerance:float=.05
    balanced_state_conditioning:bool=False
    state_teacher_mix:float=0.
    exclusive_states:bool=False
    continuous_events:bool=False
    continuous_events_version:int=1
    def __post_init__(self):
        if any(not math.isfinite(v) or v<0 for v in asdict(self).values()):raise ValueError('Invalid learned gait setting')
        if self.state_teacher_mix>1:raise ValueError('State teacher mix must be in [0,1]')

class GaitHead(nn.Module):
    def __init__(self,dim,architecture='dilated_conv_v1'):
        super().__init__()
        self.architecture=architecture
        self.input=nn.Sequential(nn.LayerNorm(dim+9),nn.Linear(dim+9,128),nn.SiLU())
        self.temporal=nn.ModuleList([nn.Sequential(nn.Conv1d(128,128,5,padding=2*d,dilation=d),nn.SiLU(),nn.Conv1d(128,128,1)) for d in (1,2,4)])
        if architecture=='global_transformer_v1':
            from mix.motion.gait.global_gait import GlobalGaitEncoder
            self.temporal=GlobalGaitEncoder()
        elif architecture!='dilated_conv_v1':
            raise ValueError('Unknown gait architecture: '+architecture)
        self.output=nn.Linear(128,6)
        nn.init.normal_(self.output.weight,std=.001);nn.init.zeros_(self.output.bias)
    def forward(self,features,mask):
        h=self.input(features)*mask[...,None]
        if self.architecture=='global_transformer_v1':
            h=self.temporal(h,mask)
        else:
            h=h.transpose(1,2)
            for block in self.temporal:h=(h+block(h))*mask[:,None]
            h=h.transpose(1,2)
        raw=self.output(h).reshape(*mask.shape,2,3)
        if getattr(self, 'exclusive_states', False):
            if getattr(self, 'continuous_events', False):
                from mix.motion.gait.gait_continuity import distribution
                return dict(logits=raw, **distribution(raw,mask,getattr(self,'continuous_events_version',1)))
            from mix.motion.gait.exclusive_gait import distribution
            return dict(logits=raw, **distribution(raw))
        return dict(logits=raw,state=raw.softmax(-1))



def init(model,config):
    model.learned_gait_enabled=bool(getattr(config,'learned_gait_enabled',False))
    if not model.learned_gait_enabled:return
    version=getattr(config,'learned_gait_format',None)
    if version not in ('states_v3','states_v4','states_v5','states_v6'):raise ValueError('Unknown learned gait checkpoint format')
    model.learned_gait_forward_enabled=version in ('states_v4','states_v5','states_v6')
    if not model.round9_enabled or not model.posture_enabled:raise ValueError('Learned gait requires round9 and root planner')
    settings_type=Settings
    if model.learned_gait_forward_enabled:
        from mix.motion.gait.learned_gait_forward import Settings as settings_type
    model.learned_gait_settings=settings_type(**getattr(config,'learned_gait_settings',{}))
    from mix.motion.gait.root_step_gait import NAMES as old_names
    model.locomotion_loss_names=tuple(k for k in model.locomotion_loss_names if k not in old_names)+NAMES
    model.learned_gait_head=GaitHead(model.latent_dim,getattr(config,'gait_planner_architecture','dilated_conv_v1'))
    if model.learned_gait_settings.continuous_events_version==3 and model.learned_gait_settings.state_teacher_mix:
        raise ValueError('Hard alternating decoder must not mix unfiltered GT commands')
    model.learned_gait_head.exclusive_states=model.learned_gait_settings.exclusive_states
    model.learned_gait_head.continuous_events=model.learned_gait_settings.continuous_events
    model.learned_gait_head.continuous_events_version=model.learned_gait_settings.continuous_events_version
    model.learned_gait_leg=nn.Sequential(nn.LayerNorm(model.latent_dim+6),nn.Linear(model.latent_dim+6,128),nn.SiLU(),nn.Linear(128,48))
    nn.init.normal_(model.learned_gait_leg[-1].weight,std=.001);nn.init.zeros_(model.learned_gait_leg[-1].bias)
    model.last_gait_plan=None
    from mix.motion.gait.trajectory_step_plan import init as init_step_plan
    init_step_plan(model,config)
    from mix.motion.gait.event_book import init as init_event_book
    init_event_book(model,config)


def features(plan):
    return plan.get('decoder_state',plan['state']).flatten(-2)


def input_features(model,condition,data):
    root=model.last_motion_plan
    origin=data.get('motion_frame',data['obj_pose'])[...,:3,3]
    extra=torch.cat((root['position']-origin,root['rotation6d']),-1)
    if not getattr(model.learned_gait_settings,'root_leg_coupled',False):extra=extra.detach()
    h=model.sequence_pos_encoder(condition.detach())
    return torch.cat((h,extra),-1)


def predict(model,condition,data,feedback=None):
    mask=data['frame_valid'].to(condition)
    if getattr(model,'event_book_enabled',False):
        from mix.motion.gait.event_book import predict as predict_book
        plan=predict_book(model,input_features(model,condition,data),data,feedback)
    elif getattr(model,'trajectory_step_enabled',False):
        from mix.motion.gait.trajectory_step_plan import predict as predict_steps
        plan=predict_steps(model,input_features(model,condition,data),data,feedback)
    else:
        plan=model.learned_gait_head(input_features(model,condition,data),mask)
    mix=model.learned_gait_settings.state_teacher_mix
    if model.training and mix and not getattr(model,'event_book_enabled',False):
        # Only ordinary teacher training uses this path. generated_rollout()
        # switches to eval, and inference never receives human GT. Keep the
        # predicted logits/state intact for classifier losses and diagnostics.
        from mix.motion.gait.step_gt import teacher_states
        from mix.motion.gait.toe_heel_integrated import segments
        if 'native_joints' not in data:
            raise ValueError('Training-only state teaching needs cached native joints')
        truth=world_points(data['native_joints'].detach(),data)
        teaching=plan['state'].detach().clone()
        for b,a,z in segments(mask):
            labels=teacher_states(points(truth[b,a:z])[...,1],model.motion_fps,
                                  exclusive=model.learned_gait_settings.exclusive_states)
            teaching[b,a:z]=F.one_hot(labels,3).to(teaching)
        plan['decoder_state']=(1-mix)*plan['state']+mix*teaching
    model.last_gait_plan=plan
    return plan


def add_velocity(model,velocity,hidden,plan):
    # The residual still predicts eight leg joints. In the opt-in coupled
    # experiment, gait objectives also update the main generator's root and
    # the planner through predict(); no new randomly initialized root head.
    state=features(plan)
    if model.learned_gait_settings.balanced_state_conditioning:
        # Experimental conditioning repair: six bounded state probabilities
        # must not disappear inside a joint normalization with 512 features.
        # Keep existing tensors/checkpoints; normalize the motion features
        # separately, centre states around 'unknown', and balance group energy.
        # No timing rule or GT state enters generation.
        norm=model.learned_gait_leg[0];dim=hidden.shape[-1]
        motion=F.layer_norm(hidden,(dim,),norm.weight[:dim],norm.bias[:dim],norm.eps)
        state=(state-1/3)*math.sqrt(3*dim/4)
        state=state*norm.weight[dim:]+norm.bias[dim:]
        delta=model.learned_gait_leg[1:](torch.cat((motion,state),-1))
    else:
        delta=model.learned_gait_leg(torch.cat((hidden,state),-1))
    delta=delta*model.learned_gait_settings.residual_gain
    if 'execution_residual' in plan:
        delta=delta+plan['execution_residual']
    if getattr(model,'trajectory_step_enabled',False) and not getattr(model,'event_book_enabled',False):
        extra=model.trajectory_step_head.leg(plan['event_raw'])
        delta=delta+model.trajectory_step_settings.residual_gain*extra
    out=velocity.clone()
    for i,j in enumerate(LEG_ROTATIONS):out[...,j*6:(j+1)*6]=out[...,j*6:(j+1)*6]+delta[...,i*6:(i+1)*6]
    return out


def robust(x,scale):return F.smooth_l1_loss(x/scale,torch.zeros_like(x),beta=.5,reduction='none')

def yaw_coordinates(world,root_rotation):
    forward=root_rotation.detach()[:,:,2].clone();forward[:,1]=0
    forward=F.normalize(forward,dim=-1,eps=1e-6)
    up=torch.zeros_like(forward);up[:,1]=1
    right=torch.cross(up,forward,dim=-1)
    axes=torch.stack((right,up,forward),-1)
    return torch.einsum('tji,tnj->tni',axes,world-world[:,:1])


def smooth(x):
    if len(x)<3:return x
    return torch.cat((x[:1],(x[:-2]+2*x[1:-1]+x[2:])/4,x[-1:]))


def marker_baseline(heights):
    # Teacher anatomical reference only. Generated feet never redefine their
    # own zero from their minimum and thereby excuse permanent hovering.
    base=torch.quantile(heights.detach(),.1,dim=0)
    base[:,:3]=base[:,:3].clamp(-.015,.025)
    return base


def state_log_probabilities(heights,fps=30.,baseline=None):
    baseline=marker_baseline(heights) if baseline is None else baseline.detach()
    rise=smooth((heights-baseline[None]).mean(-1))
    dh=torch.zeros_like(rise)
    if len(rise)>1:dh[1:]=torch.diff(rise,dim=0)*fps;dh[0]=dh[1]
    ground=(.025-rise)/.008;up=dh/.10
    # log-sigmoid keeps a correction gradient even for a severely wrong
    # hovering/grounded state; clipping log(probability) would erase it.
    return torch.stack((F.logsigmoid(ground),F.logsigmoid(-ground)+F.logsigmoid(up),
                        F.logsigmoid(-ground)+F.logsigmoid(-up)),-1)


def continuous_state(heights,fps=30.,baseline=None):
    return state_log_probabilities(heights,fps,baseline).exp()


def state_labels(heights,fps=30.):
    return continuous_state(heights,fps).detach().argmax(-1)


def occupancy_loss(probability,target_labels,tolerance=.05):
    # Each clip compares with ITSELF; no maximum standing time. A completely
    # stationary GT clip explicitly permits continuous double support.
    target=F.one_hot(target_labels,3).to(probability).detach()
    # Forward uses actual categorical decisions. Soft-only occupancy admits
    # all-ground argmax with e.g. 0.6 confidence and a misleading 0.36 ratio.
    # Straight-through is an explicit surrogate gradient, not differentiation
    # of argmax. A soft term also provides direction when neither foot votes 0.
    hard=F.one_hot(probability.argmax(-1),3).to(probability)
    decision=hard+probability-probability.detach()
    desired=(target[:,0,0]*target[:,1,0]).mean()
    def error(p):
        double=(p[:,0,0]*p[:,1,0]).mean()
        excess=F.relu((double-desired).abs()-tolerance)
        marginal=F.relu((p.mean(0)-target.mean(0)).abs()-tolerance)
        return (excess/.2).square()+.5*(marginal/.2).square().mean()
    return error(decision)+.25*error(probability)


def descriptors(world,root_rotation,floor):
    p=points(world);body=yaw_coordinates(world,root_rotation)
    return dict(heights=p[...,1]-floor,offset=body[:,[7,8]][...,[0,2]],body=body)


def align(plan,gt,band,fps=30.):
    from mix.motion.gait.joint_gait import ordered_alignment
    with torch.no_grad():
        labels=state_labels(gt['heights'],fps)
        teacher=F.one_hot(labels,3).to(plan['state']).flatten(1)
        a=plan['state'].detach().flatten(1)
        cost=torch.cdist(a[None],teacher[None]).squeeze(0).square()/a.shape[-1]
        return ordered_alignment(cost,band)


def activity(actual,gt):
    """Phase-independent range, movement and bilateral order anti-collapse."""
    from mix.motion.gait.joint_gait import crossing_wave
    def span(v):return torch.quantile(v,.95,dim=0)-torch.quantile(v,.05,dim=0)
    a=span(actual);g=span(gt.detach())
    loss=robust(F.relu(.75*g-a),.04).mean()+.25*robust(F.relu(a-1.5*g-.02),.04).mean()
    if len(actual)>1:
        av=torch.diff(smooth(actual),dim=0).abs().mean(0);gv=torch.diff(smooth(gt.detach()),dim=0).abs().mean(0)
        loss=loss+robust(F.relu(.6*gv-av),.01).mean()
    lead=actual[:,0,2]-actual[:,1,2];gl=gt[:,0,2]-gt[:,1,2]
    # Match a range of actual opposite-side passages, not a fixed left/right clock.
    ae=crossing_wave(lead).sum();ge=crossing_wave(gl.detach()).sum()
    loss=loss+.2*(F.relu(.6*ge-ae)/(ge+1)).square()
    return loss


def prediction_terms(plan,gt,fps,s):
    from mix.motion.gait.joint_gait import retime
    path=align(plan,gt,s.alignment_band,fps)
    target={k:retime(v.detach(),path) for k,v in gt.items()}
    # Match original discrete states on the common monotone alignment, without
    # creating a new height target head or selecting away ambiguous frames.
    labels=state_labels(gt['heights'],fps)[path.round().long()]
    frequency=torch.bincount(labels.flatten(),minlength=3).to(plan['logits'])
    weights=(frequency.sum()/frequency.clamp_min(1)).sqrt().clamp(max=4.)
    weights=weights/weights.mean()
    loss=F.cross_entropy(plan['logits'].reshape(-1,3),labels.flatten(),weight=weights)
    loss=loss+s.occupancy_weight*occupancy_loss(plan['state'],state_labels(gt['heights'],fps),s.occupancy_tolerance)
    target['state_labels']=labels
    return loss,target,path


def physical_diagnostics(world,floor,fps):
    p=points(world);h=p[...,1]-floor;zero=world.sum()*0
    # Contact evidence uses real point height, not predicted state or speed.
    # A toe/heel still at ground is contact; only all three clear is airborne.
    grounded=(h[:,:,:3].amin(-1)<=.025).detach()
    speed=zero
    if len(p)>1:
        pair=grounded[1:]&grounded[:-1]
        # Horizontal sliding only: do not oppose upward takeoff while a toe
        # is still leaving the floor. Airborne fast forward motion is free.
        velocity=torch.diff(p,dim=0)[...,[0,2]]*fps
        cost=robust(velocity,.1).mean((-1,-2))
        speed=(cost*pair).sum()/pair.sum().clamp_min(1)
    floor_loss=robust(F.relu(-.005-h[:,:,:3]),.02).mean()
    float_loss=robust(F.relu(h[:,:,:3].mean(-1).amin(-1)-.025),.03).mean()
    pitch=(F.relu(h[:,:,:2]-h[:,:,2:3].detach())/.025).square().mean()
    jitter=zero
    if len(p)>=5:
        air=~grounded
        same_air=air[:-4]&air[1:-3]&air[2:-2]&air[3:-1]&air[4:]
        residual=robust(high_frequency(p),.005).mean((-1,-2))
        jitter=(residual*same_air).sum()/same_air.sum().clamp_min(1)
    return dict(slip=speed,floor=floor_loss,floating=float_loss,pitch=pitch,air_jitter=jitter,grounded=grounded)


def physical_terms(world,floor,fps):
    d=physical_diagnostics(world,floor,fps)
    return d['slip']+d['floor']+d['floating']+.25*d['pitch'],d['air_jitter']


def losses(model,x,data,t,target_native):
    if getattr(model,'event_book_enabled',False):
        from mix.motion.gait.event_book import losses as book_losses
        return book_losses(model,x,data,t,target_native)
    if getattr(model,'learned_gait_forward_enabled',False):
        from mix.motion.gait.learned_gait_forward import losses as forward_losses
        return forward_losses(model,x,data,t,target_native)
    from mix.motion.gait.toe_heel_integrated import segments
    from mix.motion.gait.joint_gait import retime
    from mix.motion.gait.root_step_body_frame import canonical
    w=world_points(leg_native(model,x),data);g=world_points(target_native.detach(),data).detach()
    frame=data.get('motion_frame',data['obj_pose'])[...,:3,:3].detach()
    r=frame@model.rotations(x)[:,:,0].detach();gr=frame@model.rotations(model._encode_motion(data))[:,:,0].detach()
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
    floor=torch.broadcast_to(floor.reshape(-1,1) if floor.ndim==1 else floor,x.shape[:2])
    sums={k:x.sum()*0 for k in NAMES};count=0;s=model.learned_gait_settings;time=model.time_weight(t)
    for b,a,z in segments(data['frame_valid']):
        plan={k:v[b,a:z] for k,v in model.last_gait_plan.items()}
        pred=descriptors(w[b,a:z],r[b,a:z],floor[b,a]);gt=descriptors(g[b,a:z],gr[b,a:z],floor[b,a])
        teach,target,path=prediction_terms(plan,gt,model.motion_fps,s)
        # The head chooses a categorical state; no predicted centimetre target.
        # Execute that state using differentiable actual marker geometry, while
        # independent occupancy/activity terms prevent both networks colluding.
        actual_log_state=state_log_probabilities(pred['heights'],model.motion_fps,marker_baseline(gt['heights']))
        actual_state=actual_log_state.exp()
        chosen=F.one_hot(plan['state'].detach().argmax(-1),3).to(actual_state)
        execute=-(chosen*actual_log_state).sum(-1).mean()
        # Shared learned alignment for the whole leg chain, not a second clock.
        local=canonical(w[b,a:z],r[b,a:z]);gl=retime(canonical(g[b,a:z],gr[b,a:z]),path).detach()
        edges=((1,4),(4,7),(7,10),(2,5),(5,8),(8,11))
        morphology=torch.stack([(F.normalize(local[:,v]-local[:,u],dim=-1)-F.normalize(gl[:,v]-gl[:,u],dim=-1)).square().mean() for u,v in edges]).mean()
        support,jitter=physical_terms(w[b,a:z],floor[b,a],model.motion_fps)
        movement=activity(pred['heights'],gt['heights'])+s.occupancy_weight*occupancy_loss(actual_state,state_labels(gt['heights'],model.motion_fps),s.occupancy_tolerance)
        # Above-ground cheating cannot replace actual leg articulation.
        lp=points(local)[...,1];lg=points(canonical(g[b,a:z],gr[b,a:z]))[...,1]
        movement=movement+.5*activity(lp,lg)
        values=(teach,execute,morphology,support,movement,jitter)
        weights=(s.prediction_weight,s.execution_weight,s.morphology_weight,s.support_weight,s.activity_weight,s.jitter_weight)
        for k,v,weight in zip(NAMES,values,weights):sums[k]+=v*weight*(z-a)*(1 if k=='gait_prediction' else time[b])
        count+=z-a
    return {k+'_loss':v/max(count,1) for k,v in sums.items()}


@torch.no_grad()
def metrics(model,native,target_native,data,prefix=''):
    w=world_points(native,data);g=world_points(target_native.detach(),data);frame=data['frame_valid']
    h=w[:,:,60:66,1];gh=g[:,:,60:66,1]
    error=((h-gh).abs().mean(-1)*frame).sum()/frame.sum().clamp_min(1)
    return {prefix+'walk_coordination_score':float(error*100),prefix+'unaligned_foot_height_error_cm':float(error*100)}


@torch.no_grad()
def inference_phase(model,world,b,a,z):
    # Only predicted categorical state. No forced minimum
    # duration, alternating side or procedural progress. Ambiguity is explicit.
    support=model.last_gait_plan['state'][b,a:z].argmax(-1)==0
    swing=~support
    return dict(support=support.to(world),swing_mask=swing,events=[],
        phase_source='learned_head_no_root_clock')
