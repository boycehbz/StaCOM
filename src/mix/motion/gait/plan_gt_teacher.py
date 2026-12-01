import torch

import torch.nn.functional as F

from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d

from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS

from mix.motion.gait.trajectory_step_plan import yaw_axes

from mix.motion.gait.walkpredict import robust, mean

def enabled(model):
    return bool(getattr(model, 'v3_plan_authority_enabled', False) and
                model.v3_plan_authority_settings.get('gt_plan_teacher', False))

def match_events(pred, target, n):
    """Order- and side-preserving edit alignment; never force wrong-foot pairs."""
    npred, ngt = int(pred['count']), int(target['count'])
    # Small, detached event tables (<=16); no pose-dependent best-frame search.
    d = [[float('inf')]*(ngt+1) for _ in range(npred+1)]
    parent = {}
    d[0][0] = 0.
    for i in range(npred+1):
        for j in range(ngt+1):
            if i and d[i-1][j]+.6 < d[i][j]:
                d[i][j], parent[i,j] = d[i-1][j]+.6, (i-1,j)
            if j and d[i][j-1]+.6 < d[i][j]:
                d[i][j], parent[i,j] = d[i][j-1]+.6, (i,j-1)
            if i and j and int(pred['side'][i-1]) == int((target['first']+j-1)%2):
                cost = abs(float(pred['peak'][i-1])-float(target['peak'][j-1]))/max(n-1,1)
                if d[i-1][j-1]+cost < d[i][j]:
                    d[i][j], parent[i,j] = d[i-1][j-1]+cost, (i-1,j-1)
    pairs=[];i,j=npred,ngt
    while i or j:
        a,b=parent[i,j]
        if a==i-1 and b==j-1:
            pairs.append((a,b))
        i,j=a,b
    return pairs[::-1]

def interpolate(value, index):
    left=index.floor().long();right=(left+1).clamp_max(value.shape[1]-1)
    batch=torch.arange(len(value),device=value.device)[:,None]
    alpha=(index-left).reshape(*index.shape,*([1]*(value.ndim-2)))
    return value[batch,left]*(1-alpha)+value[batch,right]*alpha

def interpolate_rotations(value, index):
    left=index.floor().long();right=(left+1).clamp_max(value.shape[1]-1)
    batch=torch.arange(len(value),device=value.device)[:,None]
    a,b=value[batch,left],value[batch,right]
    delta=matrix_to_axis_angle(a.transpose(-1,-2)@b)
    alpha=(index-left)[...,None,None]
    return a@axis_angle_to_matrix(delta*alpha)

@torch.no_grad()
def clock(plan, target, valid):
    """Interpolate start->peak->end anchors, with one map for the whole body."""
    B,T=valid.shape;index=torch.zeros_like(valid);confidence=torch.zeros_like(valid)
    pairs_all=[]
    for b in range(B):
        n=int(valid[b].sum());n=max(n,1)
        p={k:v[b].detach().cpu() for k,v in plan['book_table'].items() if isinstance(v,torch.Tensor)}
        g={k:v[b].detach().cpu() for k,v in target.items() if isinstance(v,torch.Tensor)}
        pairs=match_events(p,g,n);pairs_all.append(pairs)
        anchors=[(0.,0.),(float(n-1),float(n-1))]
        for i,j in pairs:
            for key in ('start','peak','end'):
                # Clipped boundary events do not invent an unseen endpoint.
                a,z=float(p[key][i]),float(g[key][j])
                if 0<a<n-1 and 0<z<n-1:
                    anchors.append((a,z))
        anchors.sort()
        clean=[]
        for a,z in anchors:
            if clean and (a<=clean[-1][0]+1e-4 or z<=clean[-1][1]+1e-4):
                continue
            clean.append((a,z))
        q=valid.new_tensor(clean)
        if len(clean)<2:
            index[b,:n]=torch.arange(n,device=valid.device);confidence[b,:n]=1
            continue
        t=torch.arange(n,device=valid.device,dtype=valid.dtype)
        right=torch.searchsorted(q[:,0].contiguous(),t,right=True).clamp(1,len(q)-1);left=right-1
        fraction=((t-q[left,0])/(q[right,0]-q[left,0])).clamp(0,1)
        index[b,:n]=q[left,1]+fraction*(q[right,1]-q[left,1])
        if pairs or (int(p['count'])==0 and int(g['count'])==0):
            confidence[b,:n]=1
    return index.detach(),confidence.detach(),pairs_all

def between(a,b):
    """Minimal proper rotation from a to b, including the antiparallel case."""
    a=F.normalize(a,dim=-1);b=F.normalize(b,dim=-1)
    axis=torch.cross(a,b,dim=-1);s=axis.norm(dim=-1,keepdim=True);c=(a*b).sum(-1,keepdim=True).clamp(-1,1)
    basis=F.one_hot(a.abs().argmin(-1),3).to(a)
    fallback=F.normalize(torch.cross(a,basis,dim=-1),dim=-1)
    unit=torch.where(s>1e-6,axis/s.clamp_min(1e-6),fallback)
    angle=torch.atan2(s,c)
    return axis_angle_to_matrix(unit*angle)

def two_bone(hip,knee,ankle,goal):
    """Keep exact bone lengths and the GT knee bending plane."""
    upper=(knee-hip).norm(dim=-1,keepdim=True);lower=(ankle-knee).norm(dim=-1,keepdim=True)
    delta=goal-hip;length=delta.norm(dim=-1,keepdim=True)
    reach=length.clamp_min(1e-5).minimum(upper+lower-1e-4).maximum((upper-lower).abs()+1e-4)
    axis=F.normalize(delta,dim=-1)
    goal=hip+axis*reach
    # Transport the ORIGINAL bend direction to the new hip->ankle axis.
    # Projecting the old knee onto the NEW axis flips the knee backwards when
    # a forward landing moves that axis past the old knee position.
    old_axis=F.normalize(ankle-hip,dim=-1)
    plane=(knee-hip)-((knee-hip)*old_axis).sum(-1,keepdim=True)*old_axis
    fallback=axis.new_tensor([0.,0.,1.]).expand_as(axis)
    fallback=fallback-(fallback*old_axis).sum(-1,keepdim=True)*old_axis
    plane=torch.where(plane.norm(dim=-1,keepdim=True)>1e-5,plane,fallback)
    plane=(between(old_axis,axis)@plane[...,None]).squeeze(-1)
    plane=F.normalize(plane,dim=-1)
    along=(upper.square()+reach.square()-lower.square())/(2*reach)
    radius=(upper.square()-along.square()).clamp_min(0).sqrt()
    return hip+along*axis+radius*plane,goal,(length-reach).abs().squeeze(-1)

def local_points(native, root):
    axes=yaw_axes(root)
    return torch.einsum('btji,btnj->btni',axes,native-native[:,:,:1])

def adapt_rotations(rotations,points,goal,preserve_height=False):
    result=rotations.clone();root=rotations[:,:,0];axes=yaw_axes(root)
    errors=[]
    for side in (0,1):
        hip,knee,ankle=1+side,4+side,7+side
        desired=goal[:,:,side]
        projected=desired
        if preserve_height:
            # A too-far landing may shorten its horizontal reach, never turn
            # a grounded support demonstration into a hovering one.
            h=points[:,:,hip]
            reach=((points[:,:,knee]-h).norm(dim=-1)+
                   (points[:,:,ankle]-points[:,:,knee]).norm(dim=-1)-2e-4)
            delta=desired-h
            dy=delta[...,1].clamp(-reach,reach)
            xz=delta[...,[0,2]]
            horizontal=(reach.square()-dy.square()).clamp_min(0).sqrt()
            ratio=(horizontal/xz.norm(dim=-1).clamp_min(1e-7)).clamp_max(1.)
            projected=h+torch.stack((xz[...,0]*ratio,dy,xz[...,1]*ratio),-1)
        nk,na,error=two_bone(points[:,:,hip],points[:,:,knee],points[:,:,ankle],projected)
        if preserve_height:
            error=torch.maximum(error,(desired-na).norm(dim=-1))
        errors.append(error)
        root_global=axes.transpose(-1,-2)@root
        old_hip=root_global@rotations[:,:,hip]
        old_knee=old_hip@rotations[:,:,knee]
        old_ankle=old_knee@rotations[:,:,ankle]
        new_hip=between(points[:,:,knee]-points[:,:,hip],nk-points[:,:,hip])@old_hip
        new_knee=between(points[:,:,ankle]-points[:,:,knee],na-nk)@old_knee
        result[:,:,hip]=root_global.transpose(-1,-2)@new_hip
        result[:,:,knee]=new_hip.transpose(-1,-2)@new_knee
        result[:,:,ankle]=new_knee.transpose(-1,-2)@old_ankle
    return result,torch.stack(errors,-1)

@torch.no_grad()
def build(model, data, plan, target, valid):
    from utils.body import native_from_motion
    from mix.motion.objectives.grounding import ground_plane, vertex_heights, foot_heights
    from mix.motion.gait import event_book as eb
    index,coverage,pairs=clock(plan,target,valid)
    gt=model._encode_motion(data).detach()
    original_rotations=model.rotations(gt)
    rotations=interpolate_rotations(original_rotations,index)
    teacher=interpolate(gt,index)
    if model.v3_plan_authority_settings.get('teacher_keep_root_clock',False):
        # Existing root/upper-body supervision keeps the original clock.
        # Retiming their heights/translations would make the leg teacher assume
        # a DIFFERENT pelvis from the one the actor is required to produce.
        retimed_legs=rotations[:,:,list(LEG_ROTATIONS)].clone()
        rotations=original_rotations.clone()
        rotations[:,:,list(LEG_ROTATIONS)]=retimed_legs
        teacher=gt.clone()
    teacher[...,:312]=matrix_to_rotation_6d(rotations).flatten(-2)
    dense=model.v3_plan_authority_settings.get('dense_gt_teacher',False)
    dense_info={}
    if dense:
        from mix.motion.gait.dense_plan_teacher import reference
        rotations,dense_sole,dense_info=reference(model,gt,data['gt_sole_height'].detach(),plan,target,valid,index,pairs)
        teacher=gt.clone()
        teacher[...,:312]=matrix_to_rotation_6d(rotations).flatten(-2)
    # Do not interpolate geometry independently of rotations: decode the actual
    # retimed skeleton once; subsequent IK preserves its bone lengths.
    initial_vertices,native=native_from_motion(model,teacher,vertices=dense)
    root=rotations[:,:,0];axes=yaw_axes(root)
    points=local_points(native,root)
    feet=points[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    from mix.motion.gait import landing_target
    unified = landing_target.enabled(model)
    if unified:
        from mix.motion.gait.locomotion import world_points
        teacher_world_feet = world_points(native, data)[:,:,[60,61,62,63,64,65]]
        teacher_world_feet = teacher_world_feet.reshape(*valid.shape,2,3,3).mean(-2)
        landing_goals = landing_target.event_goals(
            teacher_world_feet,plan,model.last_motion_plan['rotation'],valid,
             model.last_motion_plan.get('position'),model.v3_plan_authority_settings)
    warped_sole=interpolate(data['gt_sole_height'].detach(),index)
    if dense:
        warped_sole=dense_sole
        decoded_initial_sole=foot_heights(vertex_heights(initial_vertices,ground_plane(data,model.ground_height)),
                                         model.left_foot_vertices,model.right_foot_vertices)
    state=plan['state'].detach().argmax(-1)
    teacher_state=interpolate(eb.rasterize(eb.target_table(target),valid.shape[1],valid)['state'],index).argmax(-1)
    phase_ok=(state==teacher_state).to(valid)*coverage[...,None]
    height=torch.where(state==0,torch.zeros_like(warped_sole),
                       torch.maximum(warped_sole.clamp_min(0),plan['height_target'].detach()))
    if model.v3_plan_authority_settings.get('teacher_respect_height_band',False):
        from mix.motion.gait.phase_clearance import band
        _,upper=band(plan,model.v3_plan_authority_settings.get('clearance_allowance_m',.03))
        height=torch.minimum(height,upper)
    for b in range(len(valid)):
        for k in range(int(plan['book_table']['count'][b])):
            p=float(plan['book_table']['peak'][b,k]);s=int(plan['book_table']['side'][b,k])
            if 0<=p<int(valid[b].sum()):
                t=min(int(round(p)),int(valid[b].sum())-1)
                height[b,t,s]=torch.maximum(height[b,t,s],plan['book_table']['height'][b,k].detach())
    shift=feet.new_zeros(feet.shape)
    shift[...,1]=height-(decoded_initial_sole if dense else warped_sole)
    plan_events=plan['book_table']
    spatial_cap=float(model.v3_plan_authority_settings.get('teacher_landing_cap_m',.25))
    matched=torch.zeros_like(phase_ok)
    spatial_pairs=([[ (i,0) for i in range(int(plan_events['count'][b])) ] for b in range(len(valid))] if dense else pairs)
    for b,items in enumerate(spatial_pairs):
        n=int(valid[b].sum())
        for i,j in items:
            a=float(plan_events['start'][b,i]);z=float(plan_events['end'][b,i]);s=int(plan_events['side'][b,i])
            aa=max(0,min(n-1,int(a)));zz=max(0,min(n-1,int(round(z))))
            t=torch.arange(n,device=valid.device,dtype=valid.dtype)
            progress=((t-a)/max(z-a,1)).clamp(0,1);progress=progress.square()*(3-2*progress)
            if unified:
                current_world = teacher_world_feet[b,zz,s] + data['motion_frame'][b,zz,:3,:3] @ (
                    axes[b,zz] @ shift[b,zz,s])
                world_delta = landing_goals[b,i] - current_world
                adjustment = (axes[b,zz].transpose(-1,-2) @
                    data['motion_frame'][b,zz,:3,:3].transpose(-1,-2) @ world_delta)[[0,2]]
            else:
                actual=(feet[b,zz,s]-feet[b,zz,1-s]-shift[b,zz,1-s])[[0,2]]
                adjustment=plan_events['landing'][b,i].detach()-actual
            norm=adjustment.norm();adjustment=adjustment*(spatial_cap/norm.clamp_min(spatial_cap))
            # Hold the spatial endpoint through stance, until next same-side
            # event takes responsibility. Adjacent targets remain continuous.
            interval=t>=a
            previous=shift[b,aa,s,[0,2]].clone()
            correction=previous[None]*(1-progress[:,None])+adjustment[None]*progress[:,None]
            for q,c in ((0,0),(2,1)):
                shift[b,:n,s,q]=torch.where(interval,correction[:,c],shift[b,:n,s,q])
            matched[b,aa:min(n,zz+1),s]=1
    # Any extra GT swing inside a predicted support interval must NOT become
    # an execution order. Retarget support to a world-fixed touchdown anchor;
    # the planner is still penalized for the omitted GT event separately.
    posed_feet=native[:,:,[60,61,62,63,64,65]].reshape(*valid.shape,2,3,3).mean(-2)
    horizontal=shift.clone();horizontal[...,1]=0
    posed_feet=posed_feet+torch.einsum('btij,btsj->btsi',axes,horizontal)
    for b in range(len(valid)):
        n=int(valid[b].sum())
        for side in (0,1):
            support=state[b,:n,side]==0
            starts=torch.where(support & ~F.pad(support[:-1],(1,0),value=False))[0]
            for start in starts.tolist():
                end=start+1
                while end<n and bool(support[end]):end+=1
                anchor=posed_feet[b,start,side].clone()
                delta=anchor-posed_feet[b,start:end,side]
                local=torch.einsum('tji,tj->ti',axes[b,start:end],delta)
                shift[b,start:end,side,0]+=local[:,0]
                shift[b,start:end,side,2]+=local[:,2]
    # Unmatched swings must still obey plan physics, but cannot silently copy
    # an opposite-foot demonstration. Their plan-count/side losses remain live.
    template_mask=torch.where(state==0,coverage[...,None],phase_ok*matched)*valid[...,None]
    goal=points[:,:,[7,8]]+shift
    rotations,max_reach_error=adapt_rotations(rotations,points,goal,preserve_height=dense)
    for iteration in range(3):
        teacher[...,:312]=matrix_to_rotation_6d(rotations).flatten(-2)
        vertices,native=native_from_motion(model,teacher,vertices=True)
        actual_sole=foot_heights(vertex_heights(vertices,ground_plane(data,model.ground_height)),
                                 model.left_foot_vertices,model.right_foot_vertices)
        points=local_points(native,root)
        if iteration==2:break
        correction=(height-actual_sole).clamp(-.05 if dense else -.02,.05 if dense else .02)
        goal=points[:,:,[7,8]].clone();goal[...,1]+=correction
        rotations,error=adapt_rotations(rotations,points,goal,preserve_height=dense)
        max_reach_error=torch.maximum(max_reach_error,error)
    # Do not advertise a clipped unreachable demonstration as an exact target.
    if dense:
        template_mask=valid[...,None].expand_as(actual_sole).clone()
    reliable=template_mask*(max_reach_error<.015)*((actual_sole-height).abs()<.003)
    if dense:
        # IK returns a reachable skeleton with exact bone lengths. Its decoded
        # joint pose remains teachable even if the requested floor/landing is
        # unreachable. Keep this residual visible instead of deleting all
        # knee/ankle supervision. Physical targets still check the real floor.
        template_mask=valid[...,None].expand_as(actual_sole).clone()
    else:
        template_mask=reliable
    return dict(rotations=rotations.detach(),points=points.detach(),sole=actual_sole.detach(),
                desired_sole=height.detach(),mask=template_mask.detach(),index=index,
                pairs=pairs,reach_error=max_reach_error.detach(),
                teacher_motion=teacher.detach(),geometric_reliability_mask=reliable.detach(),
                dense_info=dense_info)

def losses(model,x,data,plan,target,valid,native,sole):
    teacher=data.get('_gt_plan_teacher')
    if teacher is None:teacher=build(model,data,plan,target,valid)
    rotation=model.rotations(x)
    # Root and yaw are observations. Only the eight actor leg rotations are
    # live upstream through leg_surface; no root/shape/translation shortcut.
    points=local_points(native,rotation[:,:,0].detach())
    mask=teacher['mask'];pair=mask[:,1:]*mask[:,:-1]
    phase=plan['state'].detach().argmax(-1)
    def reduce(value,weight,sides,velocity=False):
        if not model.v3_plan_authority_settings.get('plan_aligned_flow',False):
            return mean(value,weight)
        labels=phase[:,1:,sides] if velocity else phase[:,:,sides]
        values=[mean(value,weight*(labels==s)) for s in range(3) if bool((weight*(labels==s)).any())]
        return torch.stack(values).mean() if values else value.sum()*0
    from mix.motion.gait.phase_clearance import band
    low,high=band(plan,model.v3_plan_authority_settings.get('clearance_allowance_m',.03))
    allowance=high-low
    position=points.sum()*0
    velocity=points.sum()*0
    direction=points.sum()*0
    groups=(([4,5],.06),([7,8],.04),([10,11],.04),([60,61,63,64],.04),([62,65],.04))
    for ids,scale in groups:
        sides=torch.tensor([0 if j in (4,7,10,60,61,62) else 1 for j in ids],device=x.device)
        p=points[:,:,ids];g=teacher['points'][:,:,ids]
        error=p-g
        # Safe extra lift is not pulled back down by a duplicate xyz target.
        vertical=error[...,1]
        error=torch.stack((error[...,0],torch.minimum(vertical,torch.zeros_like(vertical))+
                           F.relu(vertical-allowance[:,:,sides]),error[...,2]),-1)
        position+=reduce(robust(error,scale).mean(-1),mask[:,:,sides],sides)/len(groups)
        velocity+=reduce(robust(((p[:,1:]-p[:,:-1])-(g[:,1:]-g[:,:-1]))[...,[0,2]],.02).mean(-1),pair[:,:,sides],sides,True)/len(groups)
    # Rotation targets come from the SAME adapted FK demonstration. Compare
    # local hip/knee/ankle/forefoot angles, rather than independent xyz labels.
    actor=rotation[:,:,list(LEG_ROTATIONS)]
    goal=teacher['rotations'][:,:,list(LEG_ROTATIONS)]
    sides=torch.tensor([0,1,0,1,0,1,0,1],device=x.device)
    # A small angular tolerance permits safe height/landing adjustments.
    chord=(actor-goal).square().sum((-1,-2))/8
    angle=F.relu(chord-torch.sin(chord.new_tensor(2.5*torch.pi/180)).square())
    orientation=reduce(angle,mask[:,:,sides],sides)
    for a,b in ((1,4),(4,7),(7,10),(2,5),(5,8),(8,11)):
        s=0 if a in (1,4,7) else 1
        pred=F.normalize(points[:,:,b]-points[:,:,a],dim=-1)
        gt=F.normalize(teacher['points'][:,:,b]-teacher['points'][:,:,a],dim=-1)
        direction+=reduce((pred-gt).square().mean(-1),mask[:,:,s],s)/6
    # A tolerance band preserves GT toe/heel articulation without pulling a
    # safely higher whole foot down to the minimum-clearance curve.
    model.last_plan_gt_teacher=teacher
    model.last_plan_gt_teacher_metrics=dict(
        coverage=float((mask*valid[...,None]).sum()/(2*valid.sum()).clamp_min(1)),
        matched_events=sum(len(p) for p in teacher['pairs']),
        predicted_events=int(plan['book_table']['count'].sum()),
        gt_events=int(target['count'].sum()),
        max_reach_error_m=float(teacher['reach_error'].max()),
        teacher_height_mae_m=float((teacher['sole']-teacher['desired_sole']).abs().mean()))
    model.last_plan_gt_teacher_metrics['geometric_reliable_fraction']=float(
        teacher['geometric_reliability_mask'].sum()/(2*valid.sum()).clamp_min(1))
    model.last_plan_gt_teacher_metrics['supervised_teacher_height_mae_m']=float(
        ((teacher['sole']-teacher['desired_sole']).abs()*mask).sum()/mask.sum().clamp_min(1))
    result=dict(gt_plan_chain=position,gt_plan_velocity=velocity,
                gt_plan_rotation=orientation,gt_plan_direction=direction)
    from mix.motion.gait import soft_leg_execution
    if soft_leg_execution.enabled(model):
        result.update(soft_leg_execution.terms(points,teacher,plan,valid))
    from mix.motion.gait import bounded_stance
    if bounded_stance.enabled(model):
        result.update(bounded_stance.natural_terms(rotation,teacher,plan,valid))
    return result
