from contextlib import contextmanager

import math

import torch

from torch.nn import functional as F

from mix.motion.gait.event_book import rasterize

from mix.motion.gait.strict_step_plan import sample

from mix.motion.gait.trajectory_step_plan import yaw_axes, local_xz

from mix.motion.gait.locomotion import world_points

from mix.motion.objectives.raw_constraints import robust, reduce_channels

EXTRA = ('v50_plan_anchor_loss', 'v50_plan_swing_loss', 'v50_plan_travel_loss',
         'v50_plan_landing_loss', 'v50_leg_articulation_loss')

def detached(value):
    if torch.is_tensor(value): return value.detach().clone()
    if isinstance(value, dict): return {k: detached(v) for k,v in value.items()}
    return value

@contextmanager
def lifecycle(model, teacher=None):
    names = ('_shared_plan_v50', '_execution_teacher_v50', '_freeze_plan_v50')
    old = {k: getattr(model,k,None) for k in names}
    model._shared_plan_v50 = None
    model._execution_teacher_v50 = teacher
    model._freeze_plan_v50 = False
    try: yield
    finally:
        for k,v in old.items(): setattr(model,k,v)

@torch.no_grad()
def teacher(data):
    world = world_points(data['native_joints'],data)
    feet = world[:,:,60:66].reshape(*world.shape[:2],2,3,3).mean(-2)
    from utils.rotation_conversions import axis_angle_to_matrix
    pose=data['pose'];aa=pose[:,:,0,:3] if pose.ndim==4 else pose[:,:,:3]
    rotation=data['motion_frame'][...,:3,:3]@axis_angle_to_matrix(aa)
    return dict(start=data['event_target_start'], peak=data['event_target_peak'],
        end=data['event_target_end'], side=data['event_target_side'].long(),
        count=data['event_target_count'], stance=data['v2_teacher_stance'],
        feet=feet, world=world, rotation=rotation, sole=data['gt_sole_height'],valid=data['frame_valid'])

@torch.no_grad()
def spatial_plan(table, root, valid, fps, truth=None):
    """Root-reachable foot-centre targets, never recycled sliding ankles."""
    table = detached(table); root = detached(root)
    b,t = valid.shape; k = table['start'].shape[1]
    axes = yaw_axes(root['rotation']); position = root['position']
    if truth is not None:
        for key in ('start','peak','end','side','count'): table[key] = truth[key].clone()
        active = torch.arange(k,device=valid.device)[None] < table['count'][:,None]
        table.update(active=active.to(valid), gates=active.to(valid),
            side_probability=F.one_hot(table['side'],2).to(valid))
        table['start'] = table['start']+1 # recorded takeoff is still planted
    n = valid.sum(1).long()
    endpoint = sample(position,table['end'])
    end_axes = yaw_axes(sample(root['rotation'],table['end']))
    if truth is None:
        offset = torch.stack((table['landing'][...,0],torch.zeros_like(table['end']),table['landing'][...,1]),-1)
        desired = table['root_anchor']+(end_axes@offset[...,None]).squeeze(-1)
        initial_local = position.new_tensor([[.11,0,0],[-.11,0,0]])
        initial = position[:,0,None]+torch.einsum('bij,hj->bhi',axes[:,0],initial_local)
    else:
        bi = torch.arange(b,device=valid.device)[:,None];ei = table['end'].long().clamp(0,t-1)
        gt_axes=yaw_axes(truth['rotation'])
        recorded=truth['feet'][bi,ei,table['side']]-truth['world'][bi,ei,0]
        local=torch.einsum('bkji,bkj->bki',gt_axes[bi,ei],recorded)
        desired=endpoint+(end_axes@local[...,None]).squeeze(-1)
        start_offset=truth['feet'][:,0]-truth['world'][:,0,0,None]
        local0=torch.einsum('bji,bhj->bhi',gt_axes[:,0],start_offset)
        initial=position[:,0,None]+torch.einsum('bij,bhj->bhi',axes[:,0],local0)
        table['root_anchor']=endpoint.clone()
    target=initial[:,None,:,[0,2]].expand(b,t,2,2).clone()
    height=valid.new_full((b,t,2),.002)
    stance=torch.ones(b,t,2,device=valid.device,dtype=torch.bool)
    touchdown=torch.zeros_like(stance);swing=torch.zeros_like(stance)
    goals=[];launches=[];feasible_events=[];heights=table.get('height',table['height_hint']).clone()
    last=initial.clone();rows=torch.arange(b,device=valid.device)
    for event in range(k):
        side=table['side'][:,event];sign=1-2*side.to(valid)
        launch=last[rows,side].clone();goal=desired[:,event].clone()
        basis=end_axes[:,event];centre=endpoint[:,event]
        duration=((table['end'][:,event]-table['start'][:,event]+1)/fps).clamp_min(0)
        budget=torch.minimum(valid.new_full((b,),.65),1.3*duration).clamp_min(.02)
        # Project intersection, never enlarge a budget to force a step.
        for _ in range(8):
            local=local_xz(goal-centre,basis)
            lateral=(sign*local[:,0]).clamp(.08,.34)*sign
            forward=local[:,1].clamp(-.38,.38)
            bounded=torch.stack((lateral,torch.zeros_like(lateral),forward),-1)
            goal=centre+(basis@bounded[...,None]).squeeze(-1)
            delta=goal[:,[0,2]]-launch[:,[0,2]]
            step=delta*(budget/delta.norm(dim=-1).clamp_min(1e-8)).clamp_max(1)[:,None]
            goal[:,[0,2]]=launch[:,[0,2]]+step
        local=local_xz(goal-centre,basis)
        feasible=((sign*local[:,0]>=.075)&(local.norm(dim=-1)<=.52)&(duration>=.2))
        goals.append(goal);launches.append(launch);feasible_events.append(feasible)
        for actor in range(b):
            if not bool(table['active'][actor,event]):continue
            h=int(side[actor]);length=int(n[actor])
            start=int(torch.ceil(table['start'][actor,event]));end=int(torch.ceil(table['end'][actor,event]))
            s=max(0,start);e=min(length,end);left=max(0,s-1)
            if s>=length or e<=s:continue
            stance[actor,s:e,h]=False
            if start>0 and end<length:
                u=torch.linspace(0,1,end-left+1,device=valid.device,dtype=valid.dtype)
                blend=10*u**3-15*u**4+6*u**5
                a=last[actor,h,[0,2]].clone();z=goal[actor,[0,2]]
                target[actor,left:end+1,h]=a+blend[:,None]*(z-a)
                target[actor,end:,h]=z
                lift=.05 if float((z-a).norm())>=.05 else .015
                if truth is not None: lift=max(lift,float(truth['sole'][actor,s:e,h].max())-.002)
                heights[actor,event]=lift
                clock=torch.arange(left,end+1,device=valid.device,dtype=valid.dtype)
                apex=table['peak'][actor,event].clamp(left+1,end-1)
                phase=torch.where(clock<=apex, .5*(clock-left)/(apex-left), .5+.5*(clock-apex)/(end-apex))
                height[actor,left:end+1,h]=.002+lift*torch.sin(math.pi*phase).square()
                swing[actor,s:e,h]=feasible[actor];touchdown[actor,end,h]=feasible[actor]
            elif truth is not None:height[actor,s:e,h]=truth['sole'][actor,s:e,h]
        active=table['active'][:,event].bool()
        last[rows,side]=torch.where(active[:,None],goal,last[rows,side])
    goal=torch.stack(goals,1)
    table['height']=heights
    table['height_hint']=heights
    table['landing']=local_xz(goal-table['root_anchor'],end_axes)
    table['stride_start']=torch.stack(launches,1)
    table['world_landing_v50']=goal;table['feasible_v50']=torch.stack(feasible_events,1)
    stance &= valid[...,None].bool()
    if truth is not None:
        assert torch.equal(stance,truth['stance'].bool())
        height=torch.maximum(height,truth['sole'])
        height=torch.where(stance,torch.full_like(height,.002),height)
    reach=(target-position[:,:,None,[0,2]]).norm(dim=-1)<=.55
    enabled=(stance|swing)&reach&valid[...,None].bool()
    result=dict(target=target,height=height,stance=stance,swing=swing,
        touchdown=touchdown,constraint_mask=enabled,root=position,
        target_kind='world_foot_marker_centroid',clock='recorded' if truth is not None else 'predicted')
    if truth is not None:result['leg_relative_y']=truth['world'][:,:,[7,8],1]-truth['world'][:,:,[1,2],1]
    return table,result

def select(model,proposed,data,fixed=None):
    valid=data['frame_valid']
    if fixed is None:fixed=getattr(model,'_shared_plan_v50',None)
    if fixed is None:
        table,execution=spatial_plan(proposed['book_table'],model.last_motion_plan,valid,
            model.motion_fps,getattr(model,'_execution_teacher_v50',None))
    else:table,execution=fixed['book_table'],fixed['execution_v50']
    result=dict(proposed,book_table=table,execution_v50=execution)
    result.update(rasterize(table,valid.shape[1],valid))
    result['height_target']=execution['height']-.002
    if fixed is not None: result['sparse_root_delta']=fixed['sparse_root_delta']
    # Support landings use the existing descriptor embedding too.
    axes=yaw_axes(model.last_motion_plan['rotation'])
    delta=execution['target']-model.last_motion_plan['position'][:,:,None,[0,2]].detach()
    vector=torch.stack((delta[...,0],torch.zeros_like(delta[...,0]),delta[...,1]),-1)
    result['landing_offset']=torch.einsum('btji,bthj->bthi',axes,vector)[...,[0,2]]
    return result

def execution_losses(state,plan,valid):
    target=plan['execution_v50'];foot=state['foot_markers'].mean(-2)[...,[0,2]]
    enabled=target['constraint_mask'].to(valid);stance=target['stance'].to(valid)*enabled
    swing=target['swing'].to(valid)*enabled;landing=target['touchdown'].to(valid)*enabled
    error=(foot-target['target']).norm(dim=-1)
    anchor=2*reduce_channels(robust(error/.10)+robust(F.relu(error-.20)/.05),stance)
    lift=2*reduce_channels(robust((state['sole']-target['height'])/.03),swing)
    pair=swing[:,1:]*swing[:,:-1]
    residual=torch.diff(foot-target['target'],dim=1).norm(dim=-1)
    travel=reduce_channels(robust(error/.10),swing)+reduce_channels(robust(residual/.025),pair)
    land=2*reduce_channels(robust(error/.10)+robust((state['sole']-.002)/.02),landing)
    relative=state['world'][:,:,[7,8],1]-state['world'][:,:,[1,2],1]
    articulation=.5*reduce_channels(robust((relative-target['leg_relative_y'])/.08),swing)
    return dict(zip(EXTRA,(anchor,lift,travel,land,articulation)))

@torch.no_grad()
def initialize_guide(guide,model,reference,data):
    from mix.motion.contact_support import geometry
    state=geometry(model,reference,data);e=model.last_gait_plan['execution_v50']
    guide.data=data;guide.object_reference=guide.object_depth(state)
    for name in ('target','height','stance','constraint_mask'):setattr(guide,name,e[name].clone())
    guide.swing_mask=e['swing'].clone()
    if model.mix_actor is not None:guide.constraint_mask[1-model.mix_actor]=False
    guide.reference_root=state['world'][:,:,0].clone()
    guide.reference_translation=reference[...,322:325].clone()
    guide.reference_ankle=state['world'][:,:,[7,8]][...,[0,2]].clone()
    guide.reference_sole=state['sole'].clone();guide.shared_plan_v50=True
    from mix.motion.support_guidance import segments
    for b in range(len(reference)):
        n=int(data['frame_valid'][b].sum())
        for h in (0,1):
            for s,z in segments((~guide.stance[b,:n,h]).cpu().numpy()):
                if s==0 or z>=n:continue
                guide.events.append(dict(actor=b,foot=h,start=s,end=z,duration_s=(z-s+1)/guide.fps,
                    planned_travel_m=float((guide.target[b,z,h]-guide.target[b,s-1,h]).norm()),
                    target_lift_m=float(guide.height[b,s:z,h].max())))
            for s,z in segments((guide.stance[b,:n,h]&~guide.constraint_mask[b,:n,h]).cpu().numpy()):
                guide.infeasible_support.append(dict(actor=b,foot=h,start=s,end=z,reason='planned_support_outside_root_reach_55cm'))
    guide.initialized=True

def predict_velocity(self,x,data,t):
    from model.interaction import partner
    from model.sparse_planner import predict, revise_landing
    from mix.motion.gait import joint_sparse_plan
    from mix.motion.gait.walkpredict import descriptors
    from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
    from mix.motion.gait.learned_gait import input_features
    from mix.motion.gait.trajectory_step_plan import feedback
    if len(x)%2 or not data.get('_paired_people',False):raise ValueError('Paired people required')
    valid=data['frame_valid'].to(x)
    if not torch.equal(valid,partner(valid)):raise ValueError('Partners require shared frame mask')
    for block in self.blocks:block.frame_mask=valid
    data=dict(data)
    if 'conditioning_contact_points' in data:
        for key in ('points','valid','normals'):data['contact_'+key]=data['conditioning_contact_'+key]
    b,frames=x.shape[:2];condition,obj=self._build_object_condition(data)
    features=input_features(self,condition+obj,data);proposal=predict(self,features,data)
    plan=select(self,proposal,data)
    def execute(plan, observed=None):
        from mix.motion.gait.walkpredict import option
        if observed is None: observed=features.new_zeros(*valid.shape,16)
        metric=torch.cat((plan['trajectory_demand'],observed.detach()),-1)
        execution=self.event_book_executor(features.detach(),metric,plan['book_table'],valid)
        return execution['execution_residual']*(option(self,'residual_bound',.02)/.15)
    plan['execution_residual']=execute(plan)
    time=t[:,None,None].expand(b,frames,1)
    h=self.sequence_pos_encoder(self.motion_embed(torch.cat((x,time),-1))+condition
        +self.gait_plan_project(descriptors(plan).detach())*valid[...,None])
    h=h+joint_sparse_plan.condition(self,plan)*valid[...,None]
    emb=self.time_mlp(t*self.num_timesteps)[:,None].expand(-1,frames,-1)
    split=max(1,len(self.blocks)//2)
    for block in self.blocks[:split]:h=block(h,y=None,emb=emb,obj_features=obj,use_cross_attention=False)
    with torch.no_grad():
        provisional_velocity=self.out(h.detach())*self.integration_strength
        if getattr(self,'_v23_shared_root_override',None) is not None:
            from mix.motion.pair.coupled_generation import velocity as coupled_velocity
            provisional_velocity=coupled_velocity(self,x.detach(),data,t,provisional_velocity)
        provisional=self._decode_motion(x.detach()-t[:,None,None]*provisional_velocity,frame_valid=valid)
        observed=feedback(self,provisional,data,t)
    from mix.motion.pair.efficiency import enabled
    request=plan['trajectory_demand'] if enabled(self) else None
    proposal=revise_landing(self,h,predict(self,features,data,observed,request=request),valid)
    self.last_proposed_plan_v50=proposal
    revised=select(self,proposal,data,fixed=plan)
    revised['execution_residual']=execute(revised,observed)
    h=h+self.gait_plan_project(descriptors(revised).detach())*valid[...,None]
    h=h+joint_sparse_plan.condition(self,revised)*valid[...,None]
    for block in self.blocks[split:]:h=block(h,y=None,emb=emb,obj_features=obj,use_cross_attention=False)
    velocity=self.out(h).clone()
    for i,j in enumerate(LEG_ROTATIONS):velocity[...,j*6:(j+1)*6]+=revised['execution_residual'][...,i*6:(i+1)*6]
    self.last_gait_plan=revised
    return velocity*self.integration_strength
