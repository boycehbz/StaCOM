import math

import torch

import torch.nn.functional as F

from mix.motion.gait.gait_cycle_stability import pre_refine, smooth_array

from utils.body import native_from_motion

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.trajectory_step_plan import yaw_axes

from mix.motion.gait.toe_heel_integrated import segments

from utils.foot_geometry import raw_rotations

from utils.rotation_conversions import matrix_to_rotation_6d,axis_angle_to_matrix,matrix_to_axis_angle

VERSION='double_whole_arm_dynamics_v17'

def project_rotation(value):
    u,_,vh=torch.linalg.svd(value)
    d=torch.ones_like(value[...,0]);d[...,-1]=torch.linalg.det(u@vh)
    return (u*d[...,None,:])@vh

@torch.no_grad()
def filter_joints(model,motion,data,ids,window):
    result=motion.clone();rot=raw_rotations(motion)
    for b,a,z in segments(data['frame_valid']):
        target=project_rotation(smooth_array(rot[b,a:z,list(ids)],window,endpoint=True))
        six=result[b,a:z,:312].reshape(z-a,52,6)
        six[:,list(ids)]=matrix_to_rotation_6d(target)
    return model.constrain_motion(result)

@torch.no_grad()
def smooth(model,motion,data):
    # Root outliers must be removed BEFORE any reach/collision solve too.
    # Otherwise that solve already deforms the body to chase a spiking root.
    from mix.motion.refinement.body_transition import root_path
    stable=motion.clone();frame=data['motion_frame']
    for b,a,z in segments(data['frame_valid']):
        world=torch.einsum('tij,tj->ti',frame[b,a:z,:3,:3],stable[b,a:z,322:325])+frame[b,a:z,:3,3]
        world=root_path(world,model.motion_fps)
        stable[b,a:z,322:325]=torch.einsum('tji,tj->ti',frame[b,a:z,:3,:3],world-frame[b,a:z,:3,3])
    result=pre_refine(model,stable,data)
    # Single-person pre_refine covers roots/legs and lower spine (0..12).
    result=filter_joints(model,result,data,range(13,52),9)
    result=filter_joints(model,result,data,(12,15),15)
    model.last_temporal_smoothing=dict(enabled=True,version=VERSION,
        method='single_person_Savitzky_Golay_SO3',window_frames=9,neck_head_window_frames=15,
        before_contact_solver=True,object_trajectory_modified=False,
        root_world_max_shift_m=model.last_gait_stabilizer_metrics['max_root_shift_m'])
    return result

def quintic(t):return t*t*t*(10+t*(-15+6*t))

def bone_frame(direction,forward):
    a=F.normalize(direction,dim=-1)
    b=F.normalize(forward-(forward*a).sum(-1,keepdim=True)*a,dim=-1)
    return torch.stack((a,b,torch.cross(a,b,dim=-1)),-1)

def knee_poles(native,goals,forward,data):
    """Collision-aware knee swivel with fixed hip/ankle and exact bone lengths."""
    if 'collision_grid' not in data:return goals.new_zeros(*goals.shape[:-1])
    from utils.distance import query_distance
    h=native[:,:,[1,2]].detach();k=native[:,:,[4,5]].detach();a=native[:,:,[7,8]].detach()
    axis=F.normalize(goals-h,dim=-1).detach();upper=(k-h).norm(dim=-1,keepdim=True);lower=(a-k).norm(dim=-1,keepdim=True)
    reach=(goals-h).norm(dim=-1,keepdim=True).minimum(upper+lower-.001).clamp_min(.001)
    along=(upper.square()+reach.square()-lower.square())/(2*reach)
    radius=(upper.square()-along.square()).clamp_min(0).sqrt()
    plane=F.normalize(forward-(forward*axis).sum(-1,keepdim=True)*axis,dim=-1).detach()
    tangent=torch.cross(axis,plane,dim=-1)
    samples=torch.linspace(.1,.9,7,device=goals.device)[None,None,None,:,None]
    with torch.enable_grad():
        theta=torch.zeros(*goals.shape[:-1],device=goals.device,requires_grad=True)
        opt=torch.optim.Adam([theta],lr=.04)
        for _ in range(100):
            opt.zero_grad(set_to_none=True);angle=1.15*torch.tanh(theta)
            pole=torch.cos(angle)[...,None]*plane+torch.sin(angle)[...,None]*tangent
            knee=h+axis*along+radius*pole
            points=torch.cat((h[:,:,:,None]*(1-samples)+knee[:,:,:,None]*samples,
                              knee[:,:,:,None]*(1-samples)+goals[:,:,:,None]*samples),3).flatten(2,3)
            distance,reliable=query_distance(points,data)
            depth=(.06-distance).clamp_min(0)*reliable
            loss=800*depth.square().mean()+.01*angle.square().mean()+3*torch.diff(angle,n=2,dim=1).square().mean()
            loss.backward();opt.step()
    return (1.15*torch.tanh(theta)).detach()

@torch.no_grad()
def root_schedule(root,axes,initial,book,fps=30.):
    """Feasible-duration step requests from generated root motion, per actor.

    Predicted sides/durations are preferences. An overdue support foot gets a
    documented recovery event. Swing endpoints have zero velocity/acceleration;
    stance anchors never follow the moving pelvis.
    """
    n=len(root);device=root.device
    path=smooth_array(root,15,endpoint=True)
    lane=path[:,None].expand(n,2,3).clone()
    lateral=root.new_tensor([.11,-.11])
    lane+=axes[:,:,0][:,None]*lateral[None,:,None]
    anchors=initial.clone();targets=anchors[None].expand(n,2,3).clone()
    phase=torch.zeros(n,2,dtype=torch.long,device=device)
    events=[];t=0;cursor=0;previous=-1
    while t<n-9:
        look=min(n-1,t+8)
        error=(lane[t]-anchors)[...,[0,2]].norm(dim=-1)
        future=(lane[look]-anchors)[...,[0,2]].norm(dim=-1)
        if float(error.max())<.10 and float(future.max())<.20:
            t+=1;continue
        preferred=int(book['side'][cursor]) if cursor<int(book['count']) else 1-previous if previous>=0 else int(error.argmax())
        urgent=int((error+.5*future).argmax())
        side=urgent if float(error[urgent]-error[preferred])>.08 else preferred
        if side==previous and float(error[1-side])>.12:side=1-side
        predicted_duration=float(book['end'][cursor]-book['start'][cursor]) if cursor<int(book['count']) else 18.
        duration=round(min(22.,max(8.,predicted_duration)))
        # Shorten before the OTHER support leg becomes unreachable. A fixed
        # swing duration caused nearly half-metre reach deficits in the probe.
        while duration>8:
            z=min(n-1,t+duration)
            travel=(path[z]-path[t])[[0,2]].norm()
            support=(lane[t:z+1,1-side]-anchors[1-side])[...,[0,2]].norm(dim=-1).max()
            if float(travel)<=.30 and float(support)<=.38:break
            duration-=1
        end=min(n-1,t+duration)
        # Anticipate the next stance, rather than landing behind the pelvis.
        future_end=end
        while future_end<min(n-1,end+duration//2):
            if float((path[future_end+1]-path[end])[[0,2]].norm())>.12:break
            future_end+=1
        goal=lane[future_end,side].clone();goal[1]=anchors[side,1]
        start=anchors[side].clone()
        if float((goal-start)[[0,2]].norm())<.055:
            t+=1;continue
        u=torch.linspace(0,1,end-t+1,device=device,dtype=root.dtype)
        trajectory=start+(goal-start)*quintic(u)[:,None]
        height=.065
        # sin^4 gives zero endpoint velocity and acceleration.
        trajectory[:,1]+=height*torch.sin(math.pi*u).pow(4)
        targets[t:end+1,side]=trajectory
        targets[end+1:,side]=goal
        phase[t+1:end,side]=torch.where(u[1:-1]<.5,1,2)
        events.append(dict(side=side,start=t,end=end,height_m=height,
            source='predicted_preference' if cursor<int(book['count']) else 'root_support_recovery',
            predicted_event_index=cursor if cursor<int(book['count']) else None,
            predicted_duration_frames=predicted_duration,
            landing=goal.tolist(),travel_m=float((goal-start)[[0,2]].norm())))
        anchors[side]=goal;previous=side;cursor+=1;t=end
    return targets,phase,events

@torch.no_grad()
def execute(model,motion,data):
    """Coupled vertical support and leg IK; audit actual FK, not targets."""
    from mix.motion.pair.arm_reference import restore
    motion=restore(motion,getattr(model,'last_pre_solver_motion',None))
    from mix.motion.refinement.body_transition import coordinate
    if getattr(model,'upper_body_v21_enabled',False):
        from mix.motion.refinement.upper_body import restore_torso
        result=filter_joints(model,restore_torso(model,motion,data),data,(0,3,6,9,12,15),15)
    else:
        result=filter_joints(model,coordinate(motion,data,model),data,(0,3,6,9,12,15),15)
    # Remove root outliers before solving fixed foot anchors. A 3/8cm global
    # cap previously retained 60cm single-frame jumps and forced IK to fold.
    from mix.motion.refinement.body_transition import root_path as root_curve
    f=data['motion_frame'];root_shift=[]
    for b,a,z in segments(data['frame_valid']):
        world_trans=torch.einsum('tij,tj->ti',f[b,a:z,:3,:3],result[b,a:z,322:325])+f[b,a:z,:3,3]
        delta=root_curve(world_trans)-world_trans
        result[b,a:z,322:325]=torch.einsum('tji,tj->ti',f[b,a:z,:3,:3],world_trans+delta-f[b,a:z,:3,3])
        root_shift.append(float(delta.norm(dim=-1).max()))
    from mix.motion.refinement.body_transition import reach_plan
    result,reach_plan_report=reach_plan(model,result,data)
    from mix.motion.refinement.board_support import root_clearance,supports
    result,forbidden,obstacle_report=root_clearance(result,data)
    vertices,native=native_from_motion(model,result)
    world=world_points(native,data);rot=raw_rotations(result)
    frame=data['motion_frame'];axes=yaw_axes(frame[...,:3,:3]@rot[:,:,0])
    floor=torch.as_tensor(data['ground_height'],device=result.device,dtype=result.dtype)
    if floor.ndim==1:floor=floor[:,None]
    floor=torch.broadcast_to(floor,data['frame_valid'].shape)
    targets=world[:,:,[7,8]].clone();phases=torch.zeros(*targets.shape[:-1],device=result.device,dtype=torch.long)
    events=[]
    # Keep an anatomical ankle-to-sole offset, not an ankle at ground level.
    sole=torch.stack([world_points(vertices[:,:,ids],data)[...,1].amin(-1)
        for ids in (model.left_foot_vertices,model.right_foot_vertices)],-1)
    offsets=(world[:,:,[7,8],1]-sole).median(1).values.clamp(.05,.15)
    for b in range(len(result)):
        n=int(data['frame_valid'][b].sum())
        if not torch.all(data['frame_valid'][b,:n]>.5):raise ValueError('Split invalid gaps before execution')
        initial=world[b,0,[7,8]].clone()
        lane=world[b,0,0]+axes[b,0,:,0][None]*result.new_tensor([.11,-.11])[:,None]
        delta=initial[:,[0,2]]-lane[:,[0,2]]
        initial[:,[0,2]]=lane[:,[0,2]]+delta*(.12/delta.norm(dim=-1).clamp_min(.12))[:,None]
        initial[:,1]=floor[b,0]+offsets[b]+.002
        book={k:v[b] for k,v in model.last_gait_plan['book_table'].items() if torch.is_tensor(v)}
        target,phase,ev=root_schedule(world[b,:n,0],axes[b,:n],initial,book,model.motion_fps)
        target,ev=supports(target,phase,ev,forbidden,b)
        targets[b,:n]=target;phases[b,:n]=phase;events.append(ev)
    # A fixed high pelvis can make even a foot directly below the hip
    # unreachable. Correct pelvis height from bone lengths, never move floor.
    from mix.motion.pair.ground_contact import upper_envelope
    required=[]
    for side in (0,1):
        hip,knee,ankle=1+side,4+side,7+side
        length=(world[:,:,hip]-world[:,:,knee]).norm(dim=-1)+(world[:,:,knee]-world[:,:,ankle]).norm(dim=-1)-.02
        horizontal=(world[:,:,hip]-targets[:,:,side])[...,[0,2]].square().sum(-1)
        available=(length.square()-horizontal).clamp_min(.01).sqrt()
        required.append((world[:,:,hip,1]-targets[:,:,side,1]-available).clamp_min(0))
    lower=upper_envelope(torch.stack(required,-1).amax(-1,keepdim=True),data['frame_valid'],radius=4)[...,0]
    lower=lower.clamp_max(.22)
    up=frame[...,:3,:3].transpose(-1,-2)[...,1]
    result[...,322:325]-=lower[...,None]*up
    # With vertical lowering capped, find the nearest pelvis position inside
    # BOTH leg reach disks. This is support feasibility, never attraction to
    # the object. Keep anchors fixed; hand constraints are restored downstream.
    from mix.motion.refinement.support_reach import correct
    result,support_shift=correct(model,result,data,targets)
    from mix.motion.refinement.support_recovery import recover
    result,recovery_report=recover(model,result,data,targets)
    # Stable toe articulation avoids toe/heel motion under an anchored ankle.
    for index,j in ((2,10),(3,11)):
        rest=axis_angle_to_matrix(model.foot_pose_center[index])
        result[...,j*6:(j+1)*6]=matrix_to_rotation_6d(rest)
    vertices,native=native_from_motion(model,result);rot=raw_rotations(result)
    # Stable foot world orientation in each support interval. During swing,
    # smoothly interpolate toward the next landing orientation.
    parents=model.smpl.model.parents[:22].tolist()
    glob=[]
    for j in range(22):glob.append(rot[:,:,j] if j==0 else glob[parents[j]]@rot[:,:,j])
    ankle_world=axes[:,:,None].expand(-1,-1,2,-1,-1).clone()
    orientation=ankle_world.clone()
    for b in range(len(result)):
        n=int(data['frame_valid'][b].sum())
        for side in (0,1):
            reference=project_rotation(smooth_array(ankle_world[b,:n,side],15))
            old=reference[0];orientation[b,:n,side]=old
            for event in events[b]:
                if event['side']!=side:continue
                a,z=event['start'],event['end'];new=reference[z]
                u=quintic(torch.linspace(0,1,z-a+1,device=result.device))
                orientation[b,a:z+1,side]=project_rotation((1-u[:,None,None])*old+u[:,None,None]*new)
                orientation[b,z+1:n,side]=new;old=new
    local_goal=torch.einsum('btji,btsj->btsi',frame[...,:3,:3],targets-frame[...,None,:3,3])
    desired_orientation=frame[...,:3,:3].transpose(-1,-2)[:,:,None]@orientation
    # The knee bend reference is smoothed once, not recomputed from an IK
    # candidate near a straight-leg singularity at each correction iteration.
    initial_native=native.clone();initial_glob=glob
    neutral=result.clone()
    neutral[...,:312]=matrix_to_rotation_6d(torch.eye(3,device=result.device)).repeat(52)
    for index,j in ((2,10),(3,11)):
        neutral[...,j*6:(j+1)*6]=matrix_to_rotation_6d(axis_angle_to_matrix(model.foot_pose_center[index]))
    neutral[...,322:325]=0
    _,rest_native=native_from_motion(model,neutral,vertices=False)
    rest_markers=rest_native[:,:,60:66].reshape(*result.shape[:2],2,3,3).mean(-2)
    marker_offset=rest_markers-rest_native[:,:,[7,8]]
    marker_goal=targets+(orientation@marker_offset[...,None]).squeeze(-1)
    forward=torch.einsum('btji,btj->bti',frame[...,:3,:3],axes[:,:,:,2])
    rest_forward=torch.zeros_like(forward);rest_forward[...,2]=1
    max_reach=[]
    leg_chain_report=None
    if getattr(model,'leg_chain_v20_enabled',False):
        from mix.motion.refinement.leg_chain import plan
        reference=getattr(model,'last_pre_solver_motion',result)
        reference_native=native_from_motion(model,reference,vertices=False)[1]
        desired_orientation,leg_chain_report=plan(initial_native,local_goal,desired_orientation,
            up,phases,data,reference_native)
        swivel=torch.zeros_like(phases,dtype=result.dtype)
    else:
        swivel=knee_poles(initial_native,local_goal,desired_orientation[:,:,:,:,2],data)
    # Foot yaw and knee plane must agree. Changing knee swivel under a fixed
    # incompatible ankle triggers the anatomical clamp and twists the foot.
    for side in (0,1):
        for b,a,z in segments((phases[:,:,side]==0)*data['frame_valid']):
            swivel[b,a:z,side]=swivel[b,a:z,side].mean()
        for b,a,z in segments((phases[:,:,side]!=0)*data['frame_valid']):
            lo=swivel[b,max(a-1,0),side].clone();hi=swivel[b,min(z,swivel.shape[1]-1),side].clone()
            u=quintic(torch.linspace(0,1,z-a+2,device=result.device)[1:-1])
            swivel[b,a:z,side]=lo+(hi-lo)*u
    yaw_angle=up[:,:,None]*(-swivel[...,None])
    desired_orientation=axis_angle_to_matrix(yaw_angle)@desired_orientation
    orientation=frame[...,:3,:3][:,:,None]@desired_orientation
    marker_goal=targets+(orientation@marker_offset[...,None]).squeeze(-1)
    for iteration in range(8):
        proposed=rot.clone()
        for side in (0,1):
            hip,knee,ankle=1+side,4+side,7+side
            h=initial_native[:,:,hip];delta=local_goal[:,:,side]-h;axis=F.normalize(delta,dim=-1)
            upper=(initial_native[:,:,knee]-h).norm(dim=-1,keepdim=True)
            lower_length=(initial_native[:,:,ankle]-initial_native[:,:,knee]).norm(dim=-1,keepdim=True)
            distance=delta.norm(dim=-1,keepdim=True)
            reach=distance.clamp_min(1e-5).minimum(upper+lower_length-.001).maximum((upper-lower_length).abs()+.001)
            along=(upper.square()+reach.square()-lower_length.square())/(2*reach)
            foot_forward=desired_orientation[:,:,side,:,2]
            plane=F.normalize(foot_forward-(foot_forward*axis).sum(-1,keepdim=True)*axis,dim=-1)
            nk=h+axis*along+plane*(upper.square()-along.square()).clamp_min(0).sqrt()
            na=h+axis*reach;unreachable=(distance-reach).abs()
            gh=bone_frame(nk-h,plane)@bone_frame(rest_native[:,:,knee]-rest_native[:,:,hip],rest_forward).transpose(-1,-2)
            gk=bone_frame(na-nk,plane)@bone_frame(rest_native[:,:,ankle]-rest_native[:,:,knee],rest_forward).transpose(-1,-2)
            proposed[:,:,hip]=initial_glob[0].transpose(-1,-2)@gh
            proposed[:,:,knee]=gh.transpose(-1,-2)@gk
            proposed[:,:,ankle]=gk.transpose(-1,-2)@desired_orientation[:,:,side]
            if iteration==0:max_reach.append(float(unreachable.max()))
        for j in (1,2,4,5,7,8):result[...,j*6:(j+1)*6]=matrix_to_rotation_6d(proposed[:,:,j])
        result=model.constrain_motion(result)
        vv,nn=native_from_motion(model,result)
        h=torch.stack([world_points(vv[:,:,ids],data)[...,1].amin(-1) for ids in (model.left_foot_vertices,model.right_foot_vertices)],-1)-floor[...,None]
        wanted=targets[...,1]-floor[...,None]-offsets[:,None]
        shift=(wanted-h).clamp(-.03,.03)
        up=frame[...,:3,:3].transpose(-1,-2)[...,1]
        local_goal+=shift[...,None]*up[:,:,None]
        # SMPL surface markers retain small shank skinning influences. Lock the
        # actual toe/heel centre as well as the ankle, using decoded geometry.
        actual_markers=world_points(nn[:,:,60:66],data).reshape(*result.shape[:2],2,3,3).mean(-2)
        horizontal_shift=(marker_goal-actual_markers).clamp(-.025,.025);horizontal_shift[...,1]=0
        local_goal+=torch.einsum('btji,btsj->btsi',frame[...,:3,:3],horizontal_shift)
    # Do not lock a world hand orientation while changing forearm direction:
    # that creates compensating wrist flips. The coupled arm solve below starts
    # from generated local rotations, keeps collars intact and permits small
    # wrist corrections with a reference penalty and whole-arm dynamics cost.
    model.last_v11_execution=dict(version=VERSION,events_by_actor=events,leg_chain_v20=leg_chain_report,
        support_recovery=recovery_report,solid_ground_obstacle=obstacle_report,whole_body_reach_plan=reach_plan_report,elbow_wrist_anatomy_enabled=False,body_chain_coordination=True,arm_reference="generated_pre_contact",world_wrist_ik_enabled=False,
        free_hands_preserve_local_motion=True,contact_transition_frames=24,
        root_filter='global_robust_path_acceleration_endpoint_velocity_no_state_switch',
        original_predicted_count=model.last_gait_plan['book_table']['count'].tolist(),
        max_initial_unreachable_m_by_foot=max_reach,root_changed=True,
        root_vertical_lower_max_m_by_actor=lower.amax(1).tolist(),root_horizontal_changed=True,
        root_smoothing_max_shift_m_by_segment=root_shift,
        support_reach_root_shift_m_by_actor=support_shift,
        wrist_preservation_unreachable_max_m_by_side=None,
        inference_recovery_not_learned=True)
    model.last_v11_phase=phases;model.last_v11_targets=targets
    if 'collision_grid' in data:
        if data.get('_v11_clearance_pass',0)<3:
            from mix.motion.refinement.support_clearance import correction
            shift,clearance_report=correction(model,result,data)
            if clearance_report['enabled']:
                shifted=motion.clone();shifted[...,322:325]+=shift
                result=execute(model,shifted,dict(data,_v11_clearance_pass=data.get('_v11_clearance_pass',0)+1))
                model.last_v11_execution.setdefault('lower_body_clearance_replans',[]).insert(0,clearance_report)
                return result
        from mix.motion.refinement.contact_refine import refine
        result=refine(model,result,data)
    if getattr(model,'upper_body_v21_enabled',False):
        from mix.motion.refinement.upper_body import stabilize_head
        result=stabilize_head(model,result,data)
    return result
