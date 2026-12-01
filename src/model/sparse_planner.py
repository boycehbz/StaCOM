import torch

from torch import nn

import torch.nn.functional as F

from model.terminal_state import TerminalDoubleMotionModel

from model.interaction import partner

from mix.motion.gait.event_book import EventBookHead, schedule

from mix.motion.gait import joint_sparse_plan

from mix.motion.gait.walkpredict import descriptors, option, safe_landing

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

class SideEventBookHead(EventBookHead):
    def __init__(self,dim):
        super().__init__(dim)
        self.side_residual=nn.Linear(128,2)
        nn.init.zeros_(self.side_residual.weight);nn.init.zeros_(self.side_residual.bias)
    def forward(self,*args,**kwargs):
        book=super().forward(*args,**kwargs)
        base=torch.stack([book['first_logits'] if i%2==0 else book['first_logits'].flip(-1)
                          for i in range(book['event_features'].shape[1])],1)
        book['side_logits']=base+self.side_residual(book['event_features'])
        return book

def side_table(book,table):
    probability=book['side_logits'].softmax(-1);side=book.get('side_decoded',probability.argmax(-1))
    hard=F.one_hot(side,2).to(probability)
    return dict(table,side=side,soft_side=probability,side_probability=hard+probability-probability.detach())

def project(model,table):
    """The last landing of this foot is its launch, not event k-2."""
    from mix.motion.pair.efficiency import enabled,project as efficient_project
    if enabled(model):return efficient_project(model,table)
    from mix.motion.gait.strict_step_plan import sample
    from mix.motion.gait.trajectory_step_plan import yaw_axes,local_xz
    base=model.last_motion_plan;start=sample(base['position'],table['start'])
    start_axes=yaw_axes(sample(base['rotation'],table['start']));end_axes=yaw_axes(sample(base['rotation'],table['end']))
    b,k=table['side'].shape;idx=torch.arange(b,device=start.device)
    last=torch.zeros(b,2,3,device=start.device,dtype=start.dtype);seen=torch.zeros(b,2,device=start.device,dtype=torch.bool)
    goals=[];starts=[];offsets=[];budgets=[]
    for event in range(k):
        side=table['side'][:,event];sign=1-2*side.to(start)
        local=torch.stack((.11*sign,torch.zeros_like(sign),torch.zeros_like(sign)),-1)
        initial=start[:,event]+(start_axes[:,event]@local[...,None]).squeeze(-1)
        launch=torch.where(seen[idx,side,None],last[idx,side],initial)
        anchor=table['root_anchor'][:,event];launch_local=local_xz(launch-anchor,end_axes[:,event])
        desired=table['landing'][:,event];boundary=.06*sign
        minimum=(.06-sign*launch_local[:,0]).clamp_min(0)
        budget=torch.maximum(table['stride_budget'][:,event],minimum+1e-4)
        motion=desired-launch_local;scale=(budget/motion.norm(dim=-1).clamp_min(1e-6)).clamp(max=1.)
        bounded=launch_local+motion*scale[:,None];outside=sign*bounded[:,0]<.06
        radius=(budget.square()-(boundary-launch_local[:,0]).square()).clamp_min(1e-10).sqrt()
        z=torch.maximum(torch.minimum(desired[:,1],launch_local[:,1]+radius),launch_local[:,1]-radius)
        bounded=torch.stack((torch.where(outside,boundary,bounded[:,0]),torch.where(outside,z,bounded[:,1])),-1)
        local=torch.stack((bounded[:,0],torch.zeros_like(sign),bounded[:,1]),-1)
        goal=anchor+(end_axes[:,event]@local[...,None]).squeeze(-1)
        mask=F.one_hot(side,2).bool() & table['active'][:,event,None].bool()
        last=torch.where(mask[...,None],goal[:,None],last);seen=seen|mask
        goals.append(goal);starts.append(launch);offsets.append(bounded);budgets.append(budget)
    return dict(table,landing=torch.stack(offsets,1),stride_start=torch.stack(starts,1),effective_stride_budget=torch.stack(budgets,1))

def revise_landing(model,hidden,plan,valid):
    table=plan['book_table'];clock=torch.arange(hidden.shape[1],device=hidden.device,dtype=hidden.dtype)[None,:,None]
    mid=(table['start']+table['end'])[:,None]/2;width=((table['end']-table['start'])/2).clamp_min(3)[:,None]
    attention=torch.exp(-.5*((clock-mid)/width).square())*valid[...,None]
    pooled=torch.einsum('btk,btd->bkd',attention,hidden.detach())/attention.sum(1).clamp_min(1e-5)[...,None]
    delta=option(model,'landing_adjust_m',.04)*torch.tanh(model.gait_landing_adjust(pooled))
    table=project(model,dict(table,landing=safe_landing(table['landing']+delta,table['side'],.06)))
    from mix.motion.gait.event_book import rasterize
    result=dict(plan);result.update(rasterize(table,hidden.shape[1],valid))
    result.update(book_table=table,landing_adjustment=table['landing']-plan['book_table']['landing'])
    return result

def predict(model,features,data,feedback=None,request=None):
    from mix.motion.gait.trajectory_step_plan import demand
    from mix.motion.gait.plan_authority import height_floor
    valid=data['frame_valid'].to(features)
    if request is None:request=demand(model,data)
    if feedback is None:feedback=features.new_zeros(*valid.shape,16)
    metric=torch.cat((request,feedback.detach()),-1)
    features,metric=features.detach(),metric.detach()
    book=model.event_book_head(features,metric,valid)
    table=side_table(book,schedule(book,features.shape[1]))
    table,delta=joint_sparse_plan.write(model,book,table,valid)
    table['landing']=safe_landing(table['landing'],table['side'],.06)
    table=project(model,table)
    plan=model.event_book_executor(features,metric,table,valid)
    plan['sparse_root_delta']=delta;plan=height_floor(model,plan,valid)
    plan.update(book=book,trajectory_demand=request,execution_feedback=feedback.detach())
    plan['execution_residual']*=option(model,'residual_bound',.02)/.15
    return plan

class SparseDoubleMotionModel(TerminalDoubleMotionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.redundancy_v25_enabled=bool(getattr(kwargs['config'],'redundancy_v25_enabled',True))
        kwargs['config'].redundancy_v25_enabled=self.redundancy_v25_enabled
        old=self.event_book_head
        if hasattr(old,'vertical_input'):raise ValueError('Explicit migration needed for vertical-plan checkpoint')
        self.event_book_head=SideEventBookHead(self.latent_dim+9)
        result=self.event_book_head.load_state_dict(old.state_dict(),strict=False)
        assert set(result.missing_keys)=={'side_residual.weight','side_residual.bias'} and not result.unexpected_keys
        self.root_context_enabled=bool(getattr(kwargs['config'],'v7_root_context',False))
        if self.root_context_enabled:
            self.root_context_input=nn.Sequential(nn.LayerNorm(self.latent_dim),nn.Linear(self.latent_dim,128),nn.SiLU())
            self.root_context_memory=nn.GRU(128,128,batch_first=True,bidirectional=True)
            self.root_context_output=nn.Linear(256,9)
            nn.init.zeros_(self.root_context_output.weight);nn.init.zeros_(self.root_context_output.bias)

    def posture_condition(self,condition,objects,data):
        result=super().posture_condition(condition,objects,data)
        if not getattr(self,'root_context_enabled',False):return result
        from utils.rotation_conversions import rotation_6d_to_matrix,matrix_to_rotation_6d
        from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
        valid=data['frame_valid'].to(condition);length=valid.sum(1).long()
        if not torch.equal(valid.bool(),torch.arange(valid.shape[1],device=valid.device)[None]<length[:,None]):
            raise ValueError('Root context requires contiguous sequences; split invalid gaps')
        hidden=self.root_context_input(condition+objects)
        packed=pack_padded_sequence(hidden,length.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.root_context_memory(packed)
        encoded,_=pad_packed_sequence(encoded,batch_first=True,total_length=valid.shape[1])
        correction=self.root_context_output(encoded)*valid[...,None]
        plan=self.last_motion_plan;frame=data['motion_frame']
        def embedding(position,rotation):
            local=torch.einsum('btji,btj->bti',frame[...,:3,:3],position-frame[...,:3,3])
            rot=frame[...,:3,:3].transpose(-1,-2)@rotation
            return self.plan_project(torch.cat((local,matrix_to_rotation_6d(rot)),-1).detach())*valid[...,None]
        old=embedding(plan['position'],plan['rotation'])
        position=plan['position']+correction[...,:3];rotation6d=plan['rotation6d']+correction[...,3:]
        rotation=rotation_6d_to_matrix(rotation6d.reshape(-1,6)).reshape(*valid.shape,3,3)
        self.last_motion_plan=dict(position=position,rotation=rotation,rotation6d=rotation6d)
        new=embedding(position,rotation)
        return result[0]-old+new,result[1]-old+new

    def forward(self,data):
        if self.training:
            raise RuntimeError('v7 uses train_planner_v7; legacy full-body loss clocks must not be mixed')
        return super().forward(data)

    def _predict_velocity(self,x,data,t):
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
        features=input_features(self,condition+obj,data);plan=predict(self,features,data)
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
        revised=revise_landing(self,h,predict(self,features,data,observed,request=request),valid)
        h=h+self.gait_plan_project(descriptors(revised).detach())*valid[...,None]
        h=h+joint_sparse_plan.condition(self,revised)*valid[...,None]
        for block in self.blocks[split:]:h=block(h,y=None,emb=emb,obj_features=obj,use_cross_attention=False)
        velocity=self.out(h).clone()
        for i,j in enumerate(LEG_ROTATIONS):velocity[...,j*6:(j+1)*6]+=revised['execution_residual'][...,i*6:(i+1)*6]
        self.last_gait_plan=revised
        return velocity*self.integration_strength
