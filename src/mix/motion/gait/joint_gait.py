"""Whole-chain, ordered gait supervision with bounded free timing.

One monotone correspondence is shared by both legs, every joint, rotations,
foot heights and world velocities. No support list or persistent foot anchor.
The discrete correspondence is detached; every generated frame is supervised.
"""
import numpy as np
import torch
import torch.nn.functional as F
from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS, leg_native
from mix.motion.gait.walk_revised import body_points, POINTS
from mix.motion.gait.locomotion import world_points
from utils.rotation_conversions import matrix_to_rotation_6d

LOSS_NAMES = ('gait_chain_position', 'gait_chain_rotation', 'gait_chain_velocity',
              'gait_peak_valley', 'gait_ground_sequence', 'gait_alternation',
              'gait_relative_height', 'gait_relative_height_velocity',
              'gait_relative_height_peak', 'gait_relative_height_valley',
              'gait_relative_height_range', 'gait_relative_height_events',
              'gait_relative_height_signed')


def init(model, config):
    model.joint_gait_enabled = True
    model.gait_alignment_band = int(config.gait_alignment_band)
    model.gait_chain_gain = float(config.gait_chain_gain)
    model.gait_ground_gain = float(config.gait_ground_gain)
    model.gait_event_gain = float(config.gait_event_gain)
    # Relative left/right heel height uses continuous, bounded phase alignment.
    # It replaces a brittle stance-list decision: the same aligned trajectory
    # describes rising, landing, and the side exchange.
    model.gait_relative_height_gain = float(getattr(config, 'gait_relative_height_gain', 2.0))
    model.gait_relative_height_velocity_gain = float(getattr(config, 'gait_relative_height_velocity_gain', 1.0))
    model.gait_relative_height_peak_gain = float(getattr(config, 'gait_relative_height_peak_gain', 0.0))
    model.gait_relative_height_valley_gain = float(getattr(config, 'gait_relative_height_valley_gain', 0.0))
    model.gait_relative_height_range_gain = float(getattr(config, 'gait_relative_height_range_gain', 0.0))
    model.gait_relative_height_events_gain = float(getattr(config, 'gait_relative_height_events_gain', 0.0))
    model.gait_relative_height_signed_gain = float(getattr(config, 'gait_relative_height_signed_gain', 0.0))
    model.locomotion_loss_names += LOSS_NAMES
    from mix.motion.gait.travel_gait import init as init_travel
    init_travel(model,config)
    from mix.motion.gait.toe_heel_gait import init as init_toe_heel
    init_toe_heel(model, config)


def smooth(x):
    """Three-frame binomial filter; never mix padded/invalid frames."""
    if len(x) < 3:
        return x
    return torch.cat((x[:1], (x[:-2]+2*x[1:-1]+x[2:])/4, x[-1:]))


def difference(x, fps=30.):
    if len(x) < 2:
        return torch.zeros_like(x)
    d=torch.diff(x,dim=0)*fps
    return torch.cat((d[:1],d),dim=0)


def ordered_alignment(cost, band=24):
    """Detached DTW, local tempo in [0.5,2], no reverse or frozen-time path.

    Starts/ends stay anchored; interior phase may move within +/- band frames.
    Steps (1,1),(2,1),(1,2) prevent unlimited many-to-one matches. Interpolation
    fills skipped frames, so all valid predicted frames keep a target.
    """
    c=cost.detach().float().cpu().numpy()
    n,m=c.shape
    if min(n,m)<2:
        return cost.new_zeros(n)
    # At T=120, Python scalar rows are faster than hundreds of tiny NumPy
    # allocations. Same recurrence/tie ordering; float64 accumulation avoids
    # summation noise. Keep CPU work bounded and reuse the existing GT caches.
    c=c.tolist();band=max(band,abs(n-m))
    d=[[float('inf')]*m for _ in range(n)];parent=[[0]*m for _ in range(n)]
    d[0][0]=c[0][0]
    for i in range(1,n):
        row,prev=d[i],d[i-1];prev2=d[i-2] if i>1 else None
        cr,cp=c[i],c[i-1]
        for j in range(max(1,i-band),min(m,i+band+1)):
            value=cr[j];best=prev[j-1]+value;step=0
            if i>1:
                proposal=prev2[j-1]+value+.5*cp[j]
                if proposal<best:best,step=proposal,1
            if j>1:
                proposal=prev[j-2]+value+.5*cr[j-1]
                if proposal<best:best,step=proposal,2
            row[j]=best;parent[i][j]=step
    if not np.isfinite(d[-1][-1]):raise RuntimeError('No ordered gait correspondence')
    path=[];i,j=n-1,m-1
    while i or j:
        path.append((i,j));step=parent[i][j]
        i-=2 if step==1 else 1;j-=2 if step==2 else 1
        if i<0 or j<0:raise RuntimeError('Invalid gait traceback')
    path.append((0,0));path=np.asarray(path[::-1])
    match=np.interp(np.arange(n),path[:,0],path[:,1])
    assert np.all(np.diff(match)>0)
    return torch.as_tensor(match,device=cost.device,dtype=cost.dtype)


def retime(x,index):
    left=index.floor().long();right=(left+1).clamp(max=len(x)-1)
    alpha=(index-left).reshape(len(index),*([1]*(x.ndim-1)))
    return x[left]*(1-alpha)+x[right]*alpha


def local_velocity(world, fps):
    """Observe world-ground velocity, express it in detached body axes."""
    lateral=world[:,2]-world[:,1];lateral=lateral.detach().clone();lateral[:,1]=0
    lateral=F.normalize(lateral,dim=-1,eps=1e-6)
    up=torch.zeros_like(lateral);up[:,1]=1
    forward=torch.cross(lateral,up,dim=-1)
    basis=torch.stack((lateral,up,forward),-1)
    return torch.einsum('tji,tnj->tni',basis,difference(world[:,60:66],fps))


def exchange_trace(lead, margin=.04, persistence=3):
    """Diagnostic real exchanges: both sides must sustain opposite leads.

    This observes generated/GT trajectories, never chooses training frames.
    A same-sign wobble has exactly zero exchanges, regardless of variation.
    """
    x=lead.detach().cpu().numpy();state=0;candidate=0;run=0;events=[]
    for t,value in enumerate(x):
        sign=1 if value>margin else -1 if value < -margin else 0
        run=run+1 if sign and sign==candidate else int(sign!=0);candidate=sign
        if run==persistence and sign!=state:
            if state:events.append(t-persistence+1)
            state=sign
    return events


def crossing_wave(lead):
    """Smooth opposite-side passage, never accumulated absolute variation."""
    lead=smooth(smooth(lead))
    lag=min(6,len(lead)-1)
    if lag<1:return lead*0
    pos=torch.sigmoid((lead-.04)/.01)
    neg=torch.sigmoid((-lead-.04)/.01)
    crossing=pos[:-lag]*neg[lag:]+neg[:-lag]*pos[lag:]
    return F.pad(crossing,(lag//2,lag-lag//2))


def normalized_square(a,b,scale):
    return ((a-b)/scale).square().mean()


def alignment_path(p,g,band=24,fps=30.):
    """One detached phase correspondence, shared by all active gait targets."""
    # Joint position AND velocity choose one alignment for the entire chain.
    pf=p[:,POINTS].flatten(1);gf=g[:,POINTS].flatten(1)
    pd=difference(smooth(pf),fps);gd=difference(smooth(gf),fps)
    descriptor=torch.cat((pf/.08,pd/.8),-1)
    desired=torch.cat((gf/.08,gd/.8),-1)
    with torch.no_grad():
        cost=torch.cdist(descriptor[None],desired[None]).squeeze(0).square()/descriptor.shape[-1]
        path=ordered_alignment(cost,band)
    return path


def sequence_terms(p,g,r,gr,world,target_world,band=24,fps=30.):
    """All input frames here are valid. Return per-term independent scalars."""
    path=alignment_path(p,g,band,fps)
    ga=retime(g,path);ra=retime(gr,path)
    tw=retime(target_world,path)
    pos=normalized_square(p[:,POINTS],ga[:,POINTS],.05)
    rot=normalized_square(r,ra,.25)
    vel=normalized_square(difference(p[:,POINTS],fps),difference(ga[:,POINTS],fps),.5)
    # Peaks AND valleys in the same aligned anatomical chain, not independent
    # marginal distributions. Include heel/toe world height below as well.
    ph=world[:,60:66,1]
    gh=tw[:,60:66,1]
    # Recorded SMPL fitting can put the floor a few cm below zero. Calibrate
    # only a CONSTANT GT offset; never shift each frame to hide foot motion.
    gt_floor=torch.quantile(target_world[:,60:66,1].amin(-1),.1).detach()
    gh=gh-gt_floor
    # Surface keypoints sit above the dense mesh sole. Remove one constant
    # offset on each side, not per-frame minima. Absolute mesh grounding is
    # still enforced by the existing penetration/floating losses.
    ph=ph-torch.quantile(ph.amin(-1),.1).detach()
    waves=torch.cat((p[:,POINTS,1],ph),-1)
    targets=torch.cat((ga[:,POINTS,1],gh),-1)
    peak=[]
    for length in (24,48):
        length=min(length,len(p));stride=max(1,length//2)
        starts=list(range(0,len(p)-length+1,stride))
        if starts[-1]!=len(p)-length:starts.append(len(p)-length)
        for start in starts:
            a,b=smooth(waves[start:start+length]),smooth(targets[start:start+length])
            peak.append(.5*(normalized_square(a.amax(0),b.amax(0),.05)+normalized_square(a.amin(0),b.amin(0),.05)))
    pv=torch.stack(peak).mean()
    foot_v=local_velocity(world,fps);gt_foot_v=local_velocity(tw,fps)
    # ALL frames: low-speed landing intervals and high-speed swing intervals
    # come from the SAME aligned full motion. No generated support mask can
    # suppress the gradient or keep a foot anchored after it should release.
    ground=.5*(normalized_square(ph,gh,.03)+normalized_square(foot_v,gt_foot_v,.5))
    lead=p[:,7,2]-p[:,8,2];glead=ga[:,7,2]-ga[:,8,2]
    exchange=.5*(normalized_square(lead,glead,.1)+normalized_square(crossing_wave(lead),crossing_wave(glead),.25))
    # New pair-height supervision.  The difference cancels common root motion,
    # while its derivative distinguishes rising from landing.  Both use the
    # same monotone alignment as the full chain, so no support/swing list or
    # hand-valid mask can remove the gradient.
    heel=world[:,[62,65],1]
    target_heel=tw[:,[62,65],1]
    relative_height=heel[:,0]-heel[:,1]
    target_relative_height=target_heel[:,0]-target_heel[:,1]
    relative_height_loss=normalized_square(relative_height,target_relative_height,.03)
    relative_height_velocity_loss=normalized_square(
        difference(relative_height[:,None],fps),
        difference(target_relative_height[:,None],fps),.25)
    # Relative amplitude supervision.  The framewise term above is diluted
    # when a lift occupies only a short part of a window, so compare the
    # extrema and range in the same 24/48-frame windows as the existing
    # gait peak/valley term.  These are scalar heel-height differences, not
    # absolute world heights, and remain fully differentiable for `relative_height`.
    relative_height_peak=[];relative_height_valley=[];relative_height_range=[]
    for length in (24,48):
        length=min(length,len(relative_height));stride=max(1,length//2)
        starts=list(range(0,len(relative_height)-length+1,stride))
        if not starts or starts[-1]!=len(relative_height)-length:
            starts.append(len(relative_height)-length)
        for start in starts:
            a=smooth(relative_height[start:start+length])
            b=smooth(target_relative_height[start:start+length])
            amax,amin=a.amax(0),a.amin(0)
            bmax,bmin=b.amax(0),b.amin(0)
            relative_height_peak.append(normalized_square(amax,bmax,.03))
            relative_height_valley.append(normalized_square(amin,bmin,.03))
            relative_height_range.append(normalized_square(amax-amin,bmax-bmin,.03))
    relative_height_peak_loss=torch.stack(relative_height_peak).mean()
    relative_height_valley_loss=torch.stack(relative_height_valley).mean()
    relative_height_range_loss=torch.stack(relative_height_range).mean()
    # Weight frames in the rising/falling parts of the GT relative-height
    # wave.  This uses the continuous signal itself, never a support/swing
    # list, and emphasizes both lift and landing without prescribing labels.
    target_relative_velocity=difference(target_relative_height[:,None],fps)[:,0]
    event_weight=1.+3.*torch.clamp(target_relative_velocity.abs()/.25,max=1.)
    relative_height_events_loss=(((relative_height-target_relative_height)/.03).square()*event_weight).sum()/event_weight.sum().clamp_min(1e-6)
    # Signed, smooth side target keeps the two sides distinct and preserves
    # ordered changes; a hard sign() would have zero derivative.
    signed=torch.tanh(relative_height/.03)
    target_signed=torch.tanh(target_relative_height/.03)
    relative_height_signed_loss=normalized_square(signed,target_signed,1.)
    return dict(zip(LOSS_NAMES,(pos,rot,vel,pv,ground,exchange,
        relative_height_loss,relative_height_velocity_loss,
        relative_height_peak_loss,relative_height_valley_loss,
        relative_height_range_loss,relative_height_events_loss,relative_height_signed_loss))),path


def losses(model,x,data,t,target_native):
    if getattr(model,'learned_gait_enabled',False):
        from mix.motion.gait.learned_gait import losses as learned_losses
        return learned_losses(model,x,data,t,target_native)
    if getattr(model,'toe_heel_objective_version','separate_v1') in ('root_step_v1','root_step_v2','root_step_v3','root_step_v4','root_step_v5'):
        from mix.motion.gait.root_step_gait import losses as step_losses
        return step_losses(model,x,data,t,target_native)
    if getattr(model,'toe_heel_objective_version','separate_v1') == 'integrated_v2':
        from mix.motion.gait.toe_heel_integrated import losses as integrated_losses
        return integrated_losses(model,x,data,t,target_native)
    native=leg_native(model,x)
    p=body_points(native,data);g=body_points(target_native.detach(),data).detach()
    w=world_points(native,data);gw=world_points(target_native.detach(),data).detach()
    r=matrix_to_rotation_6d(model.rotations(x)[:,:,LEG_ROTATIONS])
    gr=matrix_to_rotation_6d(model.rotations(model._encode_motion(data).detach())[:,:,LEG_ROTATIONS]).detach()
    from mix.motion.gait import travel_gait
    travel_enabled=getattr(model,'travel_gait_enabled',False)
    names=LOSS_NAMES+(travel_gait.LOSS_NAMES if travel_enabled else ())
    from mix.motion.gait import toe_heel_gait
    toe_heel_enabled=getattr(model,'toe_heel_enabled',False)
    if toe_heel_enabled:names+=toe_heel_gait.LOSS_NAMES
    floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype).detach()
    if floor.ndim==1:floor=floor[:,None]
    floor=torch.broadcast_to(floor,x.shape[:2])
    time=model.time_weight(t);sums={k:x.sum()*0 for k in names};count=0
    for b in range(len(x)):
        valid=data['frame_valid'][b]>.5
        # Segment invalid gaps: never differentiate across missing frames.
        edge=torch.diff(F.pad(valid.to(torch.int8),(1,1))).cpu().numpy()
        for start,end in zip(np.where(edge==1)[0],np.where(edge==-1)[0]):
            if end<=start:continue
            sl=slice(start,end)
            values,path=sequence_terms(p[b,sl],g[b,sl],r[b,sl],gr[b,sl],w[b,sl],gw[b,sl],model.gait_alignment_band,model.motion_fps)
            if travel_enabled:
                # Replace old GT-side/phase matching with GT-count-free cycles.
                values['gait_alternation']=values['gait_alternation']*0
                values['gait_relative_height_signed']=values['gait_relative_height_signed']*0
                added,_=travel_gait.sequence_terms(w[b,sl],floor[b,sl],model.motion_fps,model.travel_gait_settings)
                values.update(added)
            if toe_heel_enabled:
                values.update(toe_heel_gait.sequence_terms(p[b,sl],retime(g[b,sl],path),model.motion_fps))
            weight=(end-start)*time[b];count+=end-start
            for k,v in values.items():sums[k]=sums[k]+v*weight
    gains=(model.gait_chain_gain/3,)*3+(model.gait_event_gain,model.gait_ground_gain,model.gait_event_gain,
        model.gait_relative_height_gain,model.gait_relative_height_velocity_gain,
        model.gait_relative_height_peak_gain,model.gait_relative_height_valley_gain,
        model.gait_relative_height_range_gain,model.gait_relative_height_events_gain,
        model.gait_relative_height_signed_gain)
    if travel_enabled:gains+=model.travel_gait_gains
    if toe_heel_enabled:gains+=model.toe_heel_gains
    return {k+'_loss':v/max(count,1)*gain for (k,v),gain in zip(sums.items(),gains)}


@torch.no_grad()
def metrics(model,native,target_native,data,prefix=''):
    if getattr(model,'learned_gait_enabled',False):
        from mix.motion.gait.learned_gait import metrics as learned_metrics
        return learned_metrics(model,native,target_native,data,prefix)
    if getattr(model,'toe_heel_objective_version','separate_v1') in ('root_step_v1','root_step_v2','root_step_v3','root_step_v4','root_step_v5'):
        from mix.motion.gait.root_step_gait import metrics as step_metrics
        return step_metrics(model,native,target_native,data,prefix)
    if getattr(model,'toe_heel_objective_version','separate_v1') == 'integrated_v2':
        from mix.motion.gait.toe_heel_integrated import metrics as integrated_metrics
        return integrated_metrics(model,native,target_native,data,prefix)
    p=body_points(native,data);g=body_points(target_native,data)
    w=world_points(native,data);gw=world_points(target_native,data)
    scores=[];real=[];expected=[];raw=[];travel_rows=[]
    from mix.motion.gait import travel_gait
    travel_enabled=getattr(model,'travel_gait_enabled',False)
    if travel_enabled:
        floor=torch.as_tensor(data.get('ground_height',model.ground_height),device=w.device,dtype=w.dtype)
        if floor.ndim==1:floor=floor[:,None]
        floor=torch.broadcast_to(floor,w.shape[:2])
    for b in range(len(p)):
        valid=data['frame_valid'][b]>.5
        pp,gg,ww,tt=p[b,valid],g[b,valid],w[b,valid],gw[b,valid]
        if len(pp)<4:continue
        dummy=pp.new_zeros(len(pp),1)
        values,path=sequence_terms(pp,gg,dummy,dummy,ww,tt,model.gait_alignment_band,model.motion_fps)
        score_keys=[k for k in LOSS_NAMES[:8] if k!='gait_chain_rotation'
                    and not (travel_enabled and k=='gait_alternation')]
        base_score=torch.stack([values[k] for k in score_keys]).mean()
        if travel_enabled:
            # Same event definition in validation and best selection; strict
            # completed steps prevent a high soft count alone winning best.
            # Reset observers at missing frames rather than bridging a gap.
            edge=torch.diff(F.pad(valid.to(torch.int8),(1,1))).cpu().numpy()
            new_scores=[]
            for start,end in zip(np.where(edge==1)[0],np.where(edge==-1)[0]):
                if end-start<2*model.travel_gait_settings.persistence_frames:continue
                sl=slice(start,end)
                terms,detail=travel_gait.sequence_terms(w[b,sl],floor[b,sl],model.motion_fps,model.travel_gait_settings)
                hard=travel_gait.strict_events(w[b,sl],floor[b,sl],model.motion_fps,model.travel_gait_settings)
                error=max(hard['minimum_steps']-hard['effective_steps'],0)+max(hard['effective_steps']-hard['maximum_steps'],0)
                new_scores.append(sum(terms[k]*gain for k,gain in zip(travel_gait.LOSS_NAMES,model.travel_gait_gains))+error**2)
                travel_rows.append(dict(travel_effective_steps=float(hard['effective_steps']),
                    travel_soft_steps=float(detail['effective_steps']),travel_step_interval_error=error,
                    travel_minimum_steps=hard['minimum_steps'],travel_maximum_steps=hard['maximum_steps'],
                    travel_distance_m=hard['distance_m']))
            if new_scores:base_score=base_score+torch.stack(new_scores).mean()
        scores.append(base_score)
        real.append(len(exchange_trace(pp[:,7,2]-pp[:,8,2])))
        expected.append(len(exchange_trace(gg[:,7,2]-gg[:,8,2])))
        raw.append(values)
    result={prefix+'walk_coordination_score':float(torch.stack(scores).mean()) if scores else 0.,
            prefix+'gait_real_exchanges':float(np.mean(real)) if real else 0.,
            prefix+'gait_GT_exchanges':float(np.mean(expected)) if expected else 0.}
    if raw:result.update({prefix+k:float(torch.stack([v[k] for v in raw]).mean()) for k in LOSS_NAMES if k!='gait_chain_rotation'})
    if travel_rows:result.update({prefix+k:float(np.mean([v[k] for v in travel_rows])) for k in travel_rows[0]})
    return result
