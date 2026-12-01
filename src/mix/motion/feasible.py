"""Opt-in V49 placement/support repair, without final IK or invented steps.

Training learns an exterior side from recorded roots with a broad allowance.
Inference has no human observations. Body clearance excludes arms and hands.
"""
import math
import torch
from torch.nn import functional as F
from mix.motion.drift import DriftGuide, DriftRootCorrection, complete_flow, root_delta
from mix.motion.stability import smooth
from mix.motion.support_guidance import segments
from mix.motion.objectives.raw_constraints import robust, reduce_channels, contact_targets
from mix.motion.gait.locomotion import world_points
from utils.distance import query_distance

VERSION='v49_feasible_placement_support_20261116'
EXTRA=('v49_exterior_side_loss','v49_body_clearance_loss','v49_pair_clearance_loss',
       'v49_complete_support_loss','v49_support_reach_loss')
BODY_SEGMENTS=((0,3,.09),(3,9,.10),(9,12,.09),(1,4,.055),(2,5,.055),
               (4,7,.045),(5,8,.045))


def body_pair_depth(world):
    """Only torso/thigh/shin pairs; no additional arm/hand collision."""
    u=torch.linspace(0,1,5,device=world.device,dtype=world.dtype)[None,None,:,None]
    points=torch.stack([world[:,:,a,None]*(1-u)+world[:,:,b,None]*u for a,b,_ in BODY_SEGMENTS],2)
    distance=torch.cdist(points[0::2].flatten(2,3),points[1::2].flatten(2,3))
    distance=distance.reshape(len(world)//2,world.shape[1],7,5,7,5).amin((3,5))
    radius=world.new_tensor([r for _,_,r in BODY_SEGMENTS])
    return F.relu(radius[:,None]+radius[None]-distance-.003)


def body_depth(state,data):
    # Points are in the fixed motion frame, as required by query_distance.
    fine=dict(data)
    if 'training_body_collision_grid' in data:
        for name in ('grid','lo','hi','scale','watertight'):
            fine['collision_'+name]=data['training_body_collision_'+name]
    signed,reliable=query_distance(state['body_points'],fine)
    depth=F.relu(-signed-.003)*reliable
    if 'body_groups_v52' in state:
        from mix.motion.lower_body_collision import REGIONS
        groups=state['body_groups_v52']
        result=torch.stack([depth[...,groups==g].amax(-1) for g in range(len(REGIONS))],-1)

        if state.get('volume_collision_v53', False):
            from mix.motion.volume_collision import capsule_depth
            result=torch.maximum(result,capsule_depth(state['world'],fine,state.get('volume_radii_v53')))
        if 'foot_volume_v54' in state:
            from mix.motion.foot_clearance import foot_depth
            feet=foot_depth(state,data)
            added=torch.cat((torch.zeros_like(result[...,:5]),feet,torch.zeros_like(result[...,:1])),-1)
            result=torch.maximum(result,added)
        return result

    return depth.reshape(*depth.shape[:2],3,-1).amax(-1)


def exterior_side_loss(world,data):
    """Recorded side is a broad training envelope, not a copied root path.

The mask does not switch at contact release. Legitimate side changes in the
recording are retained. No label is manufactured for an absent OMOMO actor.
"""
    valid=data['frame_valid']
    with torch.no_grad():
        truth=world_points(data['native_joints'],data)[:,:,0]
        center=(data['collision_lo']+data['collision_hi'])/2
        center=torch.einsum('btij,bj->bti',data['obj_pose'][...,:3,:3],center)+data['obj_pose'][...,:3,3]
        relative=(truth-center)[...,[0,2]]
        radius=relative.norm(dim=-1)
        direction=F.normalize(relative,dim=-1,eps=1e-6)
        # Up to 15cm inward flexibility. No target attracts roots further in.
        minimum=(radius-.15).clamp_min(0)
        mask=valid*(radius>.25)
    projected=((world[:,:,0]-center)[...,[0,2]]*direction).sum(-1)
    return 2*reduce_channels(robust(F.relu(minimum-projected)/.08),mask)


def complete_support_losses(state,stance,valid):
    """Whole predicted support runs, including GT/predicted clock disagreement.

No artificial swing windows and no forced projection to a stale foot target.
An infeasible run stays an error with root/leg gradients instead of vanishing.
"""
    world=state['world'];ankle=world[:,:,[7,8]]
    costs=[];reach=[]
    for actor in range(len(world)):
        for side in (0,1):
            foot_costs=[];root_costs=[]
            for s,e in segments(((stance[actor,:,side]>.5)&valid[actor].bool()).detach().cpu().numpy()):
                if e-s<3:continue
                path=ankle[actor,s:e,side][:,[0,2]]
                # Initial support position is generated, not a world GT point.
                anchor=path[:min(3,len(path))].detach().mean(0)
                offset=(path-anchor).norm(dim=-1)
                travel=torch.diff(path,dim=0).norm(dim=-1).sum()
                net=(path[-1]-path[0]).norm()
                foot_costs.append(robust(F.relu(offset-.04)/.08).mean()
                    +robust(F.relu(offset.max()-.18)/.08)
                    +.25*robust(F.relu(travel-net-.04)/.08))
                hip=world[actor,s:e,1+side];knee=world[actor,s:e,4+side]
                with torch.no_grad():
                    length=(hip-knee).norm(dim=-1)+(knee-ankle[actor,s:e,side]).norm(dim=-1)
                    height=(hip[:,1]-ankle[actor,s:e,side,1]).abs()
                    horizontal=((length*.98).square()-height.square()).clamp_min(.01).sqrt()+.05
                distance=(hip[:,[0,2]]-anchor).norm(dim=-1)
                root_costs.append(robust(F.relu(distance-horizontal)/.08).mean())
            if foot_costs:
                costs.append(torch.stack(foot_costs).mean());reach.append(torch.stack(root_costs).mean())
    zero=world.sum()*0
    return (torch.stack(costs).mean() if costs else zero,
            torch.stack(reach).mean() if reach else zero)


def training_losses(model,state,data,target):
    valid=data['frame_valid'];world=state['world']
    depth=body_depth(state,data)
    body=4*reduce_channels(robust(depth/.03),valid)
    pair=world.sum()*0
    if model.mix_actor is None:
        pair=3*reduce_channels(robust(body_pair_depth(world).amax((-1,-2))/.03).repeat_interleave(2,0),valid)
    support,reach=complete_support_losses(state,target['stance'],valid)
    result=dict(zip(EXTRA,(exterior_side_loss(world,data),body,pair,.5*support,reach)))
    if getattr(model,'lower_body_collision_v52',False):
        from mix.motion.lower_body_collision import clearance_cost, root_clearance_loss, ROOT_LOSS
        result['v49_body_clearance_loss']=4*clearance_cost(depth,valid)
        result[ROOT_LOSS]=root_clearance_loss(model,state,data)
    return result


def project_root_contact(contact_grad,feasible_grad,near,valid):
    """Remove local horizontal-root opposition; preserve limb gradients.

This is a decoded-gradient safeguard, not a promise about an optimizer step.
Within 10cm arms can still improve contact, but contact does not pull root in.
"""
    ids=[322,324];g=contact_grad[...,ids];p=feasible_grad[...,ids]
    dot=(g*p).sum(-1)
    scale=torch.minimum(dot,torch.zeros_like(dot))/p.square().sum(-1).clamp_min(1e-16)
    projected=g-scale[...,None]*p
    projected=torch.where(near[...,None],torch.zeros_like(projected),projected)
    projected=torch.where(valid[...,None]>.5,projected,g)
    result=contact_grad.clone();result[...,ids]=projected
    return result


def protect_contact(losses,motion,state,data):
    primary=sum(losses[k] for k in EXTRA)
    contact=losses['v10_contact_loss']+losses['v2_contact_execution_loss']
    g=torch.autograd.grad(contact,motion,retain_graph=True)[0]
    p=torch.autograd.grad(primary,motion,retain_graph=True)[0]
    condition=contact_targets(data)
    active=condition['contact_valid'].reshape(*motion.shape[:2],2)>.5
    distance=(state['palm'].detach()-condition['contact_points'].reshape(*motion.shape[:2],2,3)).norm(dim=-1)
    near=(torch.where(active,distance,torch.zeros_like(distance)).amax(-1)<=.10)&active.any(-1)
    projected=project_root_contact(g,p,near,data['frame_valid'])
    surrogate=(motion*(projected-g).detach()).sum()
    losses['v10_contact_loss']=losses['v10_contact_loss']+surrogate-surrogate.detach()
    return dict(contact_root_near_frames=int(near.sum()),
        contact_root_conflicting_frames=int((((g[...,[322,324]]*p[...,[322,324]]).sum(-1)<0)&data['frame_valid'].bool()).sum()))


class FeasibleRootCorrection(DriftRootCorrection):
    def __init__(self,guide,valid):
        super().__init__(guide,valid)
        guide._spent_before_endpoint_v49=guide.root_correction_spent_v49.clone()
        # Extra displacement is available only around existing collisions,
        # then accepted only after complete-Flow clearance/support checks.
        # Everywhere else the original 2cm/node budget remains.
        self.gate=valid[...,None]
        depth=getattr(guide,'escape_depth',torch.zeros_like(valid))
        local=escape_budget(depth,valid)[...,None]
        total=torch.where(depth.amax(1,keepdim=True)>.01,.18,.06)[...,None]
        self.remaining=torch.minimum(local,(total-guide.root_correction_spent_v49).clamp_min(0))
        if getattr(guide,'recovery_goal_v53',None) is not None:
            self.remaining=torch.minimum(guide.recovery_limit_v53[...,None],
                (.38-guide.root_correction_spent_v49).clamp_min(0))

    @torch.no_grad()
    def commit(self,correction):
        self.guide.root_correction_spent_v49+=correction[...,[0,2]].norm(dim=-1).amax(1)[:,None,None]
        self.guide.root_correction_calls_v49=getattr(self.guide,'root_correction_calls_v49',0)+1


def escape_budget(depth,valid):
    nearby=F.max_pool1d(depth[:,None],9,1,4)[:,0]
    return (.02+.5*nearby.clamp(0,.12))*valid


class FeasibleGuide(DriftGuide):
    def reset(self):
        super().reset()
        for name in ('recovery_goal_v53','recovery_limit_v53','recovery_mask_v53',
                     'recovery_record_v53','final_flow_node_v53',
                     'recovery_base_world_v53','recovery_base_target_v53'):
            if hasattr(self,name):delattr(self,name)

    @torch.no_grad()
    def initialize(self,model,reference,data):
        super().initialize(model,reference,data)
        # Replace relative-to-first-collision pressure with absolute depth.
        self.object_reference=None
        self.paired=model.mix_actor is None
        from mix.motion.contact_support import geometry
        state=geometry(model,reference,data)
        self.volume_v53=state.get('volume_collision_v53',False)
        if self.volume_v53 and getattr(self,'final_flow_node_v53',False):
            from mix.motion.volume_collision import prepare_recovery
            prepare_recovery(self,state,data)
        self.lower_body_v52='body_groups_v52' in state
        self.escape_depth=self.object_depth(state).amax(-1)
        if self.paired:
            self.escape_depth=torch.maximum(self.escape_depth,
                body_pair_depth(state['world']).amax((-1,-2)).repeat_interleave(2,0))

    def object_depth(self,state):
        return body_depth(state,self.data)

    def loss(self,state,valid,original,stance):
        cost=super().loss(state,valid,original,stance)
        if 'body_groups_v52' in state:
            from mix.motion.lower_body_collision import clearance_cost
            cost+=12*clearance_cost(self.object_depth(state),valid)
        else:
            cost+=12*reduce_channels(robust(self.object_depth(state)/.03),valid)
        if self.paired:
            cost+=6*reduce_channels(robust(body_pair_depth(state['world']).amax((-1,-2))/.03).repeat_interleave(2,0),valid)
        if getattr(self,'recovery_goal_v53',None) is not None:
            difference=(state['world'][:,:,0]-self.recovery_goal_v53)[...,[0,2]]
            cost+=10*reduce_channels(robust(difference/.05),valid*self.recovery_mask_v53)
        return cost

    def metadata(self):
        result=super().metadata()
        result.update(feasible_version=VERSION,object_guard='absolute sparse torso/thigh surface depth',
            body_pair_guard='absolute torso/thigh/shin capsules; no extra arm/hand scope',
            complete_flow_guard='root + per-actor object/pair penetration + ground/contact/support',
            root_safety_gate='valid frames, not disabled by infeasible support',
            body_surface_points_per_region=64,
            root_future_change_limit_per_node_m='2cm elsewhere; up to8cm around existing collisions, only after joint acceptance',
            root_future_change_limit_total_m='adaptive, not a global6cm certificate',
            root_guide_cumulative_xz_budget_m=.18,root_guide_per_endpoint_xz_budget_m=.08,
            collision_escape_requires='no regression of body collision, per-person contact, floor or stance slip')
        if getattr(self,'lower_body_v52',False):
            from mix.motion.lower_body_collision import REGIONS, VERSION as LOWER_VERSION
            result.update(feasible_version=LOWER_VERSION,object_guard='absolute per-region sparse body surface depth',
                body_regions=list(REGIONS), body_surface_points_per_region=64,
                regional_guard_peak_floor_m=.010,regional_guard_mean_floor_m=.003,
                regional_guard_peak_margin_m=.005,regional_guard_mean_margin_m=.001,
                overall_per_actor_peak_margin_m=.003,overall_per_actor_mean_margin_m=.001)
        if getattr(self,'volume_v53',False):
            result.update(volume_collision_v53=True,feasible_version='v53_volume_clearance',
                object_guard='skin plus body-centre capsule clearance',
                root_guide_cumulative_xz_budget_m=.38,root_guide_per_endpoint_xz_budget_m=.34,
                recovery_guard='per-person peak or severe mean reduction; absolute quality reported separately',
                recovery=getattr(self,'recovery_record_v53',None))
        return result


@torch.no_grad()
def endpoint_metrics(model,motion,data,stance,*,object_avoidance=True):
    from mix.motion.contact_support import geometry
    state=geometry(model,motion,data);valid=data['frame_valid'].clone()
    if model.mix_actor is not None:valid[1-model.mix_actor]=0
    def maximum(value):return (value*valid).amax(1)
    def average(value):return (value*valid).sum(1)/valid.sum(1).clamp_min(1)
    active=data['contact_valid'].reshape(*valid.shape,2)*valid[...,None]
    distance=(state['palm']-data['contact_points'].reshape(*valid.shape,2,3)).norm(dim=-1)
    contact=(F.relu(distance-.10)*active).sum((1,2))/active.sum((1,2)).clamp_min(1)
    sole=state['sole'];support=stance.to(valid)*valid[...,None]
    pair_support=support[:,1:]*support[:,:-1]
    slip=torch.diff(state['world'][:,:,[7,8]][...,[0,2]],dim=1).norm(dim=-1)
    sliding=(slip*pair_support).sum((1,2))/pair_support.sum((1,2)).clamp_min(1)
    pair=valid.new_zeros(len(valid));pair_frames=torch.zeros_like(valid)
    if model.mix_actor is None:
        pair_frames=body_pair_depth(state['world']).amax((-1,-2)).repeat_interleave(2,0)
        pair=maximum(pair_frames)
    result=dict(pair_max=pair,
        floor_max=maximum(F.relu(-sole).amax(-1)),contact_excess=contact,slip=sliding,
        collision_frames=pair_frames*valid)
    if not object_avoidance:
        return result
    regional_depth=body_depth(state,data)
    depth=regional_depth.amax(-1)
    result.update(object_max=maximum(depth),object_mean=average(depth),
        collision_frames=torch.maximum(depth,pair_frames)*valid)
    if 'body_groups_v52' in state:
        result['object_region_max']=(regional_depth*valid[...,None]).amax(1)
        result['object_region_mean']=(regional_depth*valid[...,None]).sum(1)/valid.sum(1).clamp_min(1)[:,None]
    if state.get('volume_collision_v53',False):
        result['volume_severe_mean']=average(F.relu(depth-.02))
    return result


def admissible(before,after):
    # Per person: one person's improvement cannot hide the other's worsening.
    allowances=dict(pair_max=.003,floor_max=.003,contact_excess=.005,slip=.003)
    if 'object_max' in before:
        allowances.update(object_max=.003,object_mean=.001)
    if 'object_region_max' in before:
        allowances.update(object_region_max=.005,object_region_mean=.001)
    failed=[]
    for key,margin in allowances.items():
        baseline=before[key]
        if key=='floor_max':baseline=baseline.clamp_min(.003)
        # Thin/open object SDFs and sparse skin samples fluctuate by mm as
        # stance rotates. Do not reject an otherwise better full-body step
        # solely for shallow region redistribution: overall per-person max
        # and mean checks above remain strict. New >15mm regional intrusion
        # is still rejected even if another region's peak improved.
        if key=='object_region_max':baseline=baseline.clamp_min(.010)
        if key=='object_region_mean':baseline=baseline.clamp_min(.003)
        if (after[key]>baseline+margin).any() or not torch.isfinite(after[key]).all():failed.append(key)
    return failed


@torch.no_grad()
def bounded_feedback(model,original_next,guided_next,data,start,steps,guide,limit=.02,
                     candidate_check=None):
    baseline=complete_flow(model,original_next,data,start,steps)
    check_object=getattr(guide,'object_avoidance',True)
    before=endpoint_metrics(model,baseline,data,guide.stance,object_avoidance=check_object)
    valid=data['frame_valid'].clone()
    if model.mix_actor is not None:valid[1-model.mix_actor]=0
    limits=escape_budget(before['collision_frames'],valid)
    recovery=getattr(guide,'recovery_goal_v53',None) is not None
    if recovery:
        limits=torch.minimum(guide.recovery_limit_v53,
            (.38-guide._spent_before_endpoint_v49.squeeze(-1)).clamp_min(0))
    elif getattr(model, 'contact_root_guard_relaxed', False):
        # The diagnostic renderer may relax the future-root guard while
        # retaining all feasibility checks.  The default path remains the
        # adaptive 2 cm budget returned by escape_budget().
        limits = torch.full_like(limits, float(limit)) * valid
    compact=lambda values:{k:v.tolist() for k,v in values.items() if not k.endswith('_frames')}
    alpha=1.;trials=[]
    for _ in range(5):
        candidate=original_next+alpha*(guided_next-original_next)
        final=complete_flow(model,candidate,data,start,steps)
        delta=root_delta(final,baseline,valid)
        changes=(final[...,322:325]-baseline[...,322:325])[...,[0,2]].norm(dim=-1)*valid
        ratio_to_budget=float((changes/limits.clamp_min(1e-6)).amax())
        after=endpoint_metrics(model,final,data,guide.stance,object_avoidance=check_object)
        if recovery:
            from mix.motion.volume_collision import recovery_admissible
            failed=recovery_admissible(before,after)
        else:
            failed=admissible(before,after)
        if not failed and ratio_to_budget <= 1.0001 and candidate_check is not None:
            failed.extend(candidate_check(final))
        trials.append(dict(scale=alpha,final_root_change_m=delta,root_budget_ratio=ratio_to_budget,failed=failed,
            metrics=compact(after)))
        if math.isfinite(delta) and ratio_to_budget<=1.0001 and not failed:
            # Charge only accepted completed-root movement, not an endpoint
            # proposal that was subsequently backtracked or rejected.
            guide.root_correction_spent_v49=(guide._spent_before_endpoint_v49
                +changes.amax(1)[:,None,None])
            return candidate,dict(scale=alpha,accepted=True,limit_m=float(limits.max()),trials=trials,
                baseline=compact(before))
        ratio=max(.05,min(.5,.8/max(ratio_to_budget,1e-8))) if math.isfinite(delta) else .1
        alpha*=ratio
    guide.root_correction_spent_v49=guide._spent_before_endpoint_v49
    return original_next,dict(scale=0.,accepted=False,limit_m=float(limits.max()),trials=trials,
        baseline=compact(before))
