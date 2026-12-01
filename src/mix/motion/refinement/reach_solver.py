import math

from mix.motion.pair.coordination import solver_reach

def acceptable(trial, reference, frame):
    good=torch.ones(len(frame),device=frame.device,dtype=torch.bool)
    def peak(v):return torch.where(frame>.5,v,0.).amax(1)
    def avg(v):return (v*frame).sum(1)/frame.sum(1).clamp_min(1)
    for key,ps,ms in [('floor',.005,.003),('gap',.005,.003),('collision',.005,.003),
                       ('actual_reach',.01,.005),('v5_pair_depth',.003,.001)]:
        good &= peak(trial[key]) <= peak(reference[key])+ps
        good &= avg(trial[key]) <= avg(reference[key])+ms
    good &= peak(trial['v5_foot_tilt']) <= peak(reference['v5_foot_tilt']).clamp_min(35.)+2.
    good &= avg(trial['v5_foot_tilt']) <= avg(reference['v5_foot_tilt'])+1.
    for key in ('root_acceleration','joint_acceleration','angular_acceleration'):
        mask=trial['triple'][...,None]
        if not mask.shape[1]:continue
        ta,ra=trial[key],reference[key]
        good &= ((ta*mask).sum(1)/mask.sum(1).clamp_min(1)
                 <= (ra*mask).sum(1)/mask.sum(1).clamp_min(1)*1.05+.1).all(-1)
        good &= (torch.where(mask>.5,ta,0.).amax(1)
                 <= torch.where(mask>.5,ra,0.).amax(1)*1.10+1.).all(-1)
    return good.reshape(-1,2).all(1).repeat_interleave(2)

import torch

import torch.nn.functional as F

from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d, matrix_to_axis_angle

from utils.body import native_from_motion, palm_frames

from mix.motion.gait.interaction_losses import support_anchors, add_swept_depth

from utils.distance import collision_values, self_collision

from mix.motion.gait.palm_supervision import palm_surface

from mix.motion.gait.collision_feedback import audit_with_feedback, feedback_depth

from mix.motion.gait.locomotion import world_points

from mix.motion.gait.hand_fit import hand_fit_state, swept_hand_depth, fitting_metrics

from mix.motion.objectives.temporal import correction_temporal_values, temporal_safe, smooth_increment

from mix.motion.gait.foot_ablation import add_solver_foot_cost

def hand_refinement_scales(model):
    scale=model.contact_joint_scales.clone()
    scale[[3,6,9]]=0. if getattr(model,'hand_fit_enabled',False) else .1
    scale[[20,21]]=.7;scale[22:]=1.
    if getattr(model,'spacing_enabled',False):
        allowed=torch.zeros_like(scale)
        allowed[[13,14,16,17,18,19,20,21]]=1;allowed[22:]=1
        scale=scale*allowed
    return scale

def support_weights(model, vertices, native, data):
    frame=data['frame_valid'];feet=world_points(native,data)[:,:,60:66]
    sole=torch.stack((vertices[:,:,model.left_foot_vertices,1].amin(-1),vertices[:,:,model.right_foot_vertices,1].amin(-1)),-1)
    support_probability=model.last_motion_plan['support_logits'].sigmoid().reshape(*frame.shape,2,3)
    probability=(support_probability.amax(-1) if getattr(model,'round8_enabled',False)
                 else support_probability.mean(-1))
    relative=native[:,:,[7,8]]-native[:,:,0,None]
    speed=torch.zeros_like(sole)
    if frame.shape[1]>1:
        speed[:,1:]=(relative[:,1:]-relative[:,:-1]).norm(dim=-1)*model.motion_fps
        speed[:,0]=speed[:,1]
    height=sole-sole.amin(-1,keepdim=True)
    geometric=torch.exp(-height.clamp_min(0)/.035)*torch.exp(-speed/.5)
    evidence=torch.maximum(probability*torch.exp(-height.clamp_min(0)/.08),geometric)
    if getattr(model, 'swing_enabled', False):
        from mix.motion.gait.swing import inferred_swing
        released = inferred_swing(model, sole, frame)
        evidence = evidence.masked_fill(released, 0.)
    else:
        released = torch.zeros_like(evidence, dtype=torch.bool)
    # These manipulation sequences assume at least one supporting foot.
    # Choose a lower, quieter foot, never both high swing feet indiscriminately.
    fallback=(height+.03*speed).masked_fill(released, float('inf')).argmin(-1)
    chosen=F.one_hot(fallback,2).to(sole)
    if getattr(model,'round8_enabled',False):
        # Never pin a released swing foot, including a two-foot airborne
        # interval. Retain heel/toe pivots instead of anchoring all 3 points.
        chosen=chosen*(~released).to(sole)
    evidence=torch.maximum(evidence,.65*chosen)
    evidence=evidence*frame[...,None]
    stance=evidence>.5
    weights=(evidence*stance).repeat_interleave(3,-1)
    if getattr(model,'round8_enabled',False):
        foot_points=feet.reshape(*frame.shape,2,3,3)
        low=foot_points[...,1].amin(-1,keepdim=True)
        pivot=foot_points[...,1]<=low+.015
        weights=weights*pivot.flatten(-2).to(weights)
    grounded=feet.clone();grounded[...,1]-=sole.repeat_interleave(3,-1)
    point_stance=(weights>0) if getattr(model,'round8_enabled',False) else stance.repeat_interleave(3,-1)
    anchors=support_anchors(grounded,point_stance)
    return weights,anchors,stance

def objective_improves(score, baseline_score, candidate):
    finite=torch.isfinite(candidate).flatten(1).all(1)&torch.isfinite(score).all(1)
    gain=(score.sum(1)-baseline_score.sum(1)).reshape(-1,2).sum(1)<-1e-6
    return (finite.reshape(-1,2).all(1)&gain).repeat_interleave(2)

def scoped_phase_score(body_cost, hand_cost, phase):
    """Score both costs; hand targets cannot supply a body-phase gradient."""
    return body_cost+(hand_cost.detach() if phase=='body' else hand_cost)

@torch.no_grad()
def closed_loop(model, x, data):
    emitted_reference=x.detach().clone()
    from mix.motion.refinement.leg_postprocess import enabled as leg_post_enabled
    leg_post = leg_post_enabled(model)
    from mix.motion.refinement import swing_height_post
    preserved_height=None
    height_post_metrics={}
    if swing_height_post.enabled(model):
        # Snapshot BEFORE the rotation/translation stabilizer too: preserving
        # only its output would silently accept height already lost there.
        from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
        generated_v,_=native_from_motion(model,x)
        observed_sole=foot_heights(vertex_heights(generated_v,ground_plane(data,model.ground_height)),
                                   model.left_foot_vertices,model.right_foot_vertices)
        preserved_height=swing_height_post.envelope(observed_sole,model.last_gait_plan,data['frame_valid'])
        from mix.motion.gait.landing_target import enabled as unified_landing
        if unified_landing(model):
            from mix.motion.gait.phase_clearance import band
            _, upper = band(model.last_gait_plan,
                            model.v3_plan_authority_settings.get('clearance_allowance_m', .03))
            lowering = model.last_gait_plan['state'].argmax(-1) == 2
            preserved_height = torch.where(lowering,
                                           torch.minimum(preserved_height, upper),
                                           preserved_height)
    from mix.motion.pair.root_follow import prepare
    x=prepare(model,x,data)
    reference=x.detach().clone();best=reference.clone();frame=data['frame_valid']
    B,T=frame.shape
    fit_enabled=getattr(model,'hand_fit_enabled',False)
    round8=getattr(model,'round8_enabled',False)
    round9=getattr(model,'round9_enabled',False)
    def exact_audit(vertices):
        return audit_with_feedback(vertices,data,model.sparse_hands.ids,
                                   hand_tolerance=model.hand_penetration_tolerance_m if fit_enabled else .002,
                                   hand_sides=model.sparse_hands.side)
    active=data['contact_valid'].squeeze(2)*frame[...,None]
    target=data['contact_points'].squeeze(2)
    normals=F.normalize(data['contact_normals'].squeeze(2),dim=-1)
    initial_v,initial_n=native_from_motion(model,best)
    from mix.motion.refinement.foot_execution_repair import enabled as repair_enabled
    foot_repair = repair_enabled(model) and leg_post
    extra_foot_range = None
    if foot_repair:
        from mix.motion.refinement.foot_execution_repair import repair_strength
        from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
        heights = vertex_heights(initial_v,ground_plane(data,model.ground_height))
        initial_sole = foot_heights(heights,model.left_foot_vertices,model.right_foot_vertices)
        ground = torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
        if ground.ndim == 1:
            ground = ground[:,None]
        ground = torch.broadcast_to(ground,frame.shape)
        markers = world_points(initial_n,data)[:,:,[60,61,62,63,64,65],1].reshape(B,T,2,3)-ground[...,None,None]
        extra_foot_range = repair_strength(markers,initial_sole,model.last_gait_plan['state'],frame)
    stance_reference=None
    if getattr(getattr(model,'root_stance_settings',None),'enabled',False) and not getattr(model,'walkpredict_v3_enabled',False):
        from mix.motion.gait.root_step_stance import solver_reference
        stance_reference=solver_reference(model,initial_n,data,initial_v)
    if not round9:
        weight,anchors,stance=support_weights(model,initial_v,initial_n,data)
    swing_mask = None
    if getattr(model, 'swing_enabled', False) and not round9:
        from mix.motion.gait.swing import inferred_swing
        sole = torch.stack((initial_v[:,:,model.left_foot_vertices,1].amin(-1),
                            initial_v[:,:,model.right_foot_vertices,1].amin(-1)), -1)
        # Fix phase from generated reference, not optimization candidates:
        # raising a sliding support foot cannot evade its anchoring objective.
        swing_mask = inferred_swing(model, sole, frame)
    reference_rot=model.rotations(reference)
    heading=reference_rot[:,:,0,:,2][...,[0,2]]
    heading=F.normalize(heading,dim=-1)
    ids=torch.unique(torch.cat((model.object_penetration_vertices,model.sparse_hands.ids)))
    feedback=None
    from mix.motion.gait import unified_body_spacing as shared_spacing
    reciprocal_feedback=None
    if shared_spacing.enabled(model):
        reciprocal_feedback=shared_spacing.feedback(model,initial_v,data)
    model.closed_loop_trace=[]
    model.closed_loop_candidates=[]
    model.last_grounding_metrics={'raw_'+k:float(v) for k,v in model.ground_metrics(initial_v,data).items()}

    def measure(candidate,phase='hand'):
        v,n=native_from_motion(model,candidate)
        hand=v[:,:,model.sparse_hands.ids]
        palms=model.sparse_hands.palms(hand)
        surface=palm_surface(model,hand,target)
        contact=((surface-target).square().sum(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)
        foot=world_points(n,data)[:,:,60:66]
        if round9:
            from mix.motion.gait.pelvis_relative_legs import preservation_score
            foot_error=preservation_score(n,initial_n,data)
        else:
            foot_error=((foot-anchors).square().sum(-1)*weight).sum(-1)/weight.sum(-1).clamp_min(1)
        slide=torch.zeros_like(frame)
        foot_speed=torch.zeros_like(foot[...,0])
        tracking=torch.zeros_like(frame)
        if T>1:
            if not round9:
                pair=weight[:,1:]*weight[:,:-1]
                speed=(foot[:,1:]-foot[:,:-1])[...,[0,2]]*model.motion_fps
                foot_speed[:,1:]=speed.norm(dim=-1)
                slide[:,1:]=(speed.square().sum(-1)*pair).sum(-1)/pair.sum(-1).clamp_min(1)
            hands=active[:,1:]*active[:,:-1]
            speed=((palms[:,1:]-palms[:,:-1])-(target[:,1:]-target[:,:-1]))*model.motion_fps
            tracking[:,1:]=(F.smooth_l1_loss(speed,torch.zeros_like(speed),beta=.1,reduction='none').mean(-1)*hands).sum(-1)/hands.sum(-1).clamp_min(1)
        depth,_=collision_values(v[:,:,ids],data)
        depth=add_swept_depth(depth,v[:,:,ids],data)
        collision=depth.amax(-1)
        ground=torch.as_tensor(data.get('ground_height',model.ground_height),device=v.device,dtype=v.dtype)
        if ground.ndim==1:ground=ground[:,None]
        ground=torch.broadcast_to(ground,frame.shape)
        floor=torch.relu(ground-v[...,1].amin(-1))
        sole=torch.stack((v[:,:,model.left_foot_vertices,1].amin(-1),v[:,:,model.right_foot_vertices,1].amin(-1)),-1)-ground[...,None]
        gap=torch.relu(sole.amin(-1)-.005)
        if getattr(getattr(model,'learned_gait_settings',None),'full_swing_support_release',False):
            from mix.motion.gait.learned_gait_forward import grounding_height
            phase_labels=model.last_gait_plan['state'].argmax(-1).detach()
            gap=torch.relu(grounding_height(sole,phase_labels)-.005)
        selfdep=self_collision(n).amax(-1)
        normal=palm_frames(n)[...,2]*model.palm_normal_sign[None,None,:,None]
        orientation=((1+(normal*normals).sum(-1)).square()*active).sum(-1)/active.sum(-1).clamp_min(1)
        rot=model.rotations(candidate)
        torso=F.normalize(n[:,:,12]-n[:,:,0],dim=-1)
        upright=torch.relu(.82-rot[:,:,0,1,1]).square()+torch.relu(.65-torso[...,1]).square()
        facing=F.normalize(rot[:,:,0,:,2][...,[0,2]],dim=-1)
        heading_error=(facing-heading).square().sum(-1)
        exact=feedback_depth(v,data,feedback)
        # Preserve the body/hand gradient scopes. Dense hand objectives must
        # not turn body translation into a way to reach contact targets.
        if phase in ('body','feet'):
            body,_=collision_values(v[:,:,model.object_penetration_vertices],data)
            objective_collision=body.amax(-1)
            exact_objective=feedback_depth(v,data,feedback,'body')
        else:
            objective_collision=collision
            exact_objective=exact
        common=4000*objective_collision.square()+3000*floor.square()+1000*selfdep.square()+6000*exact_objective.square()
        if shared_spacing.enabled(model):
            # The arm/hand phase may change upper arms too. Keep the SAME
            # body safety score there, but reciprocal_cost explicitly removes
            # every wrist/finger derivative; hand collision itself is unchanged.
            common=common+shared_spacing.solver_cost(model,candidate,v,n,data,reciprocal_feedback)
        safety=None
        if getattr(model,'interaction_safety_enabled',False):
            from mix.motion.gait.interaction_safety import terms as safety_terms
            safety=safety_terms(model,candidate,v,n,data)
            # Shared definitions with training; hand/body costs belong to the
            # arm phase and cannot push the pelvis toward a contact point.
            solver_weights=getattr(model,'interaction_safety_solver_weights',{'body':1.,'feet':.5})
            # Safety is a local correction cue. Keep the existing collision,
            # grounding and gait objectives dominant so the root cannot escape
            # a hand/foot overlap by making a sudden turn.
            common=common+solver_weights['body']*safety['body']+solver_weights['feet']*safety['feet']
        if getattr(model,'foot_landing_repair_enabled',False):
            from mix.motion.refinement.foot_landing_repair import settings
            # Keep an outward force for shallow residual penetration too.
            common=common+settings(model).collision_linear_weight*(objective_collision+exact_objective)
        hand_cost=torch.zeros_like(frame)
        rotation_continuity=torch.zeros_like(frame)
        fit=None
        if fit_enabled:
            if round8:
                from mix.motion.gait.contact_step_dynamics import contact_state
                fit=contact_state(model,hand,n,data)
            elif getattr(model,'hand_recovery_enabled',False):
                from mix.motion.gait.hand_recovery import recovery_state
                fit=recovery_state(model,hand,n,data)
            else:
                fit=hand_fit_state(model,hand,n,data)
            hand_depth_per_hand=swept_hand_depth(model,hand,data,fit)
            hand_depth=hand_depth_per_hand.amax(-1)
            hand_cost=8000*hand_depth.square()+40*hand_depth
            if 'recovery' in fit:
                hand_cost=hand_cost+8000*fit['recovery'].mean(-1)
            orientation=(fit['orientation']*active).sum(-1)/active.sum(-1).clamp_min(1)
            contact_objective=(fit['reach']*active).sum(-1)/active.sum(-1).clamp_min(1)
        else:contact_objective=contact
        if safety is not None:
            solver_weights=getattr(model,'interaction_safety_solver_weights',{'hand':.75})
            hand_cost=hand_cost+solver_weights['hand']*safety['hand']
        if round8:
            from mix.motion.gait.contact_step_dynamics import solver_dynamics
            # Distance uses metres with a linear far-field slope. The final
            # trajectory shares the same material contact anchor as training.
            hand_cost=hand_cost+model.round8_solver_contact_weight*contact_objective+model.round8_solver_normal_weight*orientation
            # Linear penetration cost retains a strong outward gradient even
            # near the surface; exact hand triangles and swept SDF agree with
            # reach/orientation in the SAME objective, without a hard veto.
            hand_cost=hand_cost+model.round8_solver_collision_weight*(hand_depth+feedback_depth(v,data,feedback,'hand'))
            dynamics_rot=rot
            if getattr(model,'learned_gait_enabled',False):
                from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
                dynamics_rot=rot[:,:,[j for j in range(rot.shape[2]) if j not in LEG_ROTATIONS]]
            dynamics,rotation_continuity=solver_dynamics(model,fit,dynamics_rot,data)
            # Hand retention cannot provide a root/leg gradient in body phase.
            hand_cost=hand_cost+dynamics
        else:
            hand_cost=hand_cost+150*contact_objective+.15*orientation+.3*tracking
        # Hand costs still participate in whole-objective step selection in
        # the body phase, but supply no gradient to root/spine/leg variables.
        # The following hand phase differentiates these costs normally.
        # Preserve the archived arithmetic for default coefficients, while
        # allowing the foot ablation to reach final generation as well.
        body_cost=(common+model.leg_refinement_weight*foot_error if round9
                   else add_solver_foot_cost(model,common,foot_error,slide))
        body_cost=body_cost+3000*gap.square()+4*upright+.5*heading_error+rotation_continuity
        if getattr(model,'foot_landing_repair_enabled',False):
            from mix.motion.refinement.foot_landing_repair import settings,swing_clearance
            from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
            repair=settings(model)
            if repair.swing_clearance_weight and not getattr(model,'walkpredict_v3_enabled',False):
                real_sole=foot_heights(vertex_heights(v,ground_plane(data,model.ground_height)),
                                      model.left_foot_vertices,model.right_foot_vertices)
                clearance,_=swing_clearance(real_sole,model.last_gait_plan['state'].argmax(-1),
                                           frame,repair.swing_clearance_m,continuous=repair.continuous_clearance,decay_lowering=repair.continuous_lowering)
                clearance=clearance.sum(-1)
                # Only the feet phase sees this objective, including during
                # step selection. Otherwise even a detached term could reward
                # a body-phase root shift indirectly through acceptance.
                if phase=='feet':
                    body_cost=body_cost+repair.swing_clearance_weight*clearance
            if phase=='feet' and not getattr(model,'walkpredict_v3_enabled',False) and (repair.true_stance_weight or repair.true_stance_flat_weight or repair.true_stance_speed_weight):
                from mix.motion.gait.gait_continuity import stance_terms
                from mix.motion.gait.root_step_stance import points
                real_sole=foot_heights(vertex_heights(v,ground_plane(data,model.ground_height)),
                                      model.left_foot_vertices,model.right_foot_vertices)
                wp=world_points(n,data)
                ground=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
                if ground.ndim==1:ground=ground[:,None]
                ground=torch.broadcast_to(ground,frame.shape)
                extra=[]
                for bi in range(B):
                    markers=points(wp[bi])[:,:,:3].clone();markers[...,1]-=ground[bi,:,None,None]
                    terms=stance_terms(markers,real_sole[bi],model.last_gait_plan['state'][bi].argmax(-1),frame[bi],model.motion_fps)
                    extra.append((repair.true_stance_weight*terms['ground']+repair.true_stance_flat_weight*terms['flat']).mean(-1)
                                 +repair.true_stance_speed_weight*terms['speed'])
                body_cost=body_cost+torch.stack(extra)
        if phase in ('body','feet') and getattr(model,'foot_landing_repair_enabled',False):
            from mix.motion.refinement.foot_landing_repair import settings
            repair = settings(model)
            if repair.ankle_correction_pose_weight or repair.ankle_correction_acceleration_weight:
                from mix.motion.gait.ankle_execution import correction_cost
                body_cost = body_cost + correction_cost(
                    rot, reference_rot, frame, repair.ankle_correction_pose_weight,
                    repair.ankle_correction_acceleration_weight)
        if leg_post and getattr(model,'walkpredict_v3_enabled',False) and phase in ('body','feet'):
            from mix.motion.gait.walkpredict import solver_terms
            from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
            event_sole=foot_heights(vertex_heights(v,ground_plane(data,model.ground_height)),
                                   model.left_foot_vertices,model.right_foot_vertices)
            body_cost=body_cost+solver_terms(model,world_points(n,data),event_sole,data,world_points(initial_n,data),phase)
            if preserved_height is not None:
                body_cost=body_cost+swing_height_post.preservation_cost(event_sole,preserved_height)
            from mix.motion.gait import bounded_stance
            if bounded_stance.enabled(model) and phase=='feet':
                body_cost=body_cost+bounded_stance.correction_continuity(rot,reference_rot,frame)
        elif phase=='feet' and getattr(model,'trajectory_step_enabled',False):
            from mix.motion.gait.trajectory_step_plan import solver_terms
            from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
            event_sole=foot_heights(vertex_heights(v,ground_plane(data,model.ground_height)),
                                   model.left_foot_vertices,model.right_foot_vertices)
            body_cost=body_cost+solver_terms(model,world_points(n,data),event_sole,data,world_points(initial_n,data))
        if stance_reference is not None:
            from mix.motion.gait.root_step_stance import solver_cost
            stance_cost,_=solver_cost(model,candidate,data,stance_reference)
            body_cost=body_cost+stance_cost
        if swing_mask is not None:
            from mix.motion.gait.swing import refinement_loss
            body_cost = body_cost + model.swing_refinement_weight*refinement_loss(n, initial_n, data, swing_mask)
        root_cost, actual_reach = solver_reach(n,target,active)
        body_cost = body_cost + model.actual_root_solver_weight*root_cost
        from mix.motion.objectives.feasibility import solver_terms as v5_terms
        v5_cost, v5_metrics = v5_terms(model,candidate,n,data)
        body_cost = body_cost+v5_cost
        score=scoped_phase_score(body_cost,hand_cost,'body' if phase=='feet' else phase)
        # Keep changes smooth relative to the generated sequence, without
        # confusing temporal regularity with actual stance anchoring.
        offset=candidate[...,322:325]-reference[...,322:325]
        if T>1:
            score[:,1:]+=2*(offset[:,1:]-offset[:,:-1]).square().sum(-1)*model.motion_fps**2
        score=score*frame
        metrics=dict(contact=contact,foot=foot_error,collision=collision,floor=floor,selfcollision=selfdep,
                     exact=exact,orientation=orientation,tracking=tracking,slide=slide,gap=gap,upright=upright,
                     foot_speed=foot_speed)
        metrics['actual_reach']=actual_reach
        metrics.update(v5_metrics)
        if safety is not None:
            metrics.update(safety_hand_body_depth=safety['hand_depth'],safety_feet_excess=safety['feet_excess'])
        if fit_enabled:
            metrics['hand_depth']=hand_depth
            metrics['hand_depth_per_hand']=hand_depth_per_hand
            metrics['fit_rate']=(fit['basic_fit']*active).sum(-1)/active.sum(-1).clamp_min(1)
            metrics['hand_basic_fit']=fit['basic_fit']&(active>.5)
        metrics.update(correction_temporal_values(model,candidate,n,data))
        if T>2:
            # Absolute temporal cost includes legs; final paired admission
            # still checks the complete emitted curve against original motion.
            joint_acc=metrics['joint_acceleration'];angular_acc=metrics['angular_acceleration']
            score[:,2:]+=(.004*metrics['root_acceleration'].mean(-1)
                          +.008*joint_acc.mean(-1)
                          +.002*angular_acc.mean(-1))*metrics['triple']
        return score,metrics,v,n

    _,initial,_,_=measure(best)
    _,raw_initial,_,_=measure(emitted_reference)
    original_metrics={k:v.clone() for k,v in raw_initial.items()}
    # Stabilization is an intermediate proposal, not the emitted output. A
    # small temporary reach change may be repaired by the following root/arm
    # solve. Keep all physical/temporal checks now; enforce raw reach on the
    # FINAL pair. Rejecting the whole smoother early preserves noisy motion.
    staged_reference={k:v.clone() for k,v in original_metrics.items()}
    for key in ('actual_reach','collision'):
        staged_reference[key]=torch.maximum(initial[key],original_metrics[key])
    initial_ok=acceptable(initial,staged_reference,frame)
    from mix.motion.pair.diagnose_guard import rejection_details
    initial_rejections=rejection_details(initial,staged_reference,frame)
    model.last_root_follow_metrics['initial_rejections']=initial_rejections
    print('V5B_INITIAL',initial_rejections,flush=True)
    best=torch.where(initial_ok[:,None,None],best,emitted_reference)
    model.last_motion_plan['position']=torch.where(initial_ok[:,None,None],
        model.last_motion_plan['position'],model.last_root_follow_metrics['original_plan_position'])
    model.last_root_follow_metrics['prepared_pair_accepted']=initial_ok.tolist()
    reference=best.detach().clone()
    initial_v,initial_n=native_from_motion(model,best)
    reference_rot=model.rotations(reference)
    optimization_reference={k:v.clone() for k,v in original_metrics.items()}
    for key in ('actual_reach','collision'):
        optimization_reference[key]=torch.where(initial_ok[:,None],staged_reference[key],original_metrics[key])
    # Remember full paired candidates that already satisfy the original checks.
    feasible=emitted_reference.detach().clone()
    feasible_score=measure(feasible)[0].sum(1).reshape(-1,2).sum(1)
    feasible_found=torch.zeros(B//2,device=x.device,dtype=torch.bool)
    def retain(candidate):
        nonlocal feasible,feasible_score,feasible_found
        value,trial,_,_=measure(candidate)
        safe=acceptable(trial,original_metrics,frame).reshape(-1,2).all(1)
        score=value.sum(1).reshape(-1,2).sum(1)
        take=safe&torch.isfinite(score)&((score<feasible_score)|~feasible_found)
        feasible=torch.where(take.repeat_interleave(2)[:,None,None],candidate.detach(),feasible)
        feasible_score=torch.where(take,score,feasible_score)
        feasible_found|=take
    retain(best)

    initial_palms=model.sparse_hands.palms(initial_v[:,:,model.sparse_hands.ids])
    initial_surface=palm_surface(model,initial_v[:,:,model.sparse_hands.ids],target)
    count=active.sum().clamp_min(1)
    average=lambda p:float(((p-target).norm(dim=-1)*active).sum()/count)
    accepted_counts={'body':0,'hand':0,'feet':0};exact_passes=[]

    def settle_height():
        """Backtrack a smooth Y curve or constant offset for the full window."""
        nonlocal best
        if not leg_post:
            return
        score,baseline,v,_=measure(best,'body')
        ground=torch.as_tensor(data.get('ground_height',model.ground_height),device=v.device,dtype=v.dtype)
        if ground.ndim==1:ground=ground[:,None]
        sole=torch.minimum(v[:,:,model.left_foot_vertices,1].amin(-1),v[:,:,model.right_foot_vertices,1].amin(-1))-ground
        shift=smooth_increment((-sole).clamp(-.1,.1)[...,None],frame).squeeze(-1)
        low=torch.where(frame>.5,sole,torch.inf).amin(1)
        low=torch.where(torch.isfinite(low),low,0.)
        constant=(-low).clamp(-.1,.1)[:,None]*frame
        # A single unusually low swing frame must not lift the whole sequence.
        curves = (shift,) if foot_repair else (shift,constant)
        for curve in curves:
            base=best.clone();accepted=torch.zeros(B,device=x.device,dtype=torch.bool)
            for factor in (1.,.5,.125,.03125):
                candidate=base.clone();candidate[...,323]+=factor*curve
                value,trial,_,_=measure(candidate,'body')
                good=(objective_improves(value,score,candidate)&~accepted
                      &acceptable(trial,optimization_reference,frame))
                best=torch.where(good[:,None,None],candidate,best)
                accepted|=good
                if accepted.all():break
            accepted_counts['body']+=int((((best-base).abs().amax(-1)>1e-7)*frame).sum())
            score,baseline,_,_=measure(best,'body')

    def optimize(iterations):
        nonlocal best,reciprocal_feedback
        if shared_spacing.enabled(model):
            reverse_v,_=native_from_motion(model,best)
            reciprocal_feedback=shared_spacing.feedback(model,reverse_v,data)
        phases=('body','feet','hand') if leg_post and getattr(model,'foot_landing_repair_enabled',False) else ('body','hand')
        for phase in phases:
            phase_foot_range = extra_foot_range
            if (foot_repair and phase=='feet' and
                    model.v3_plan_authority_settings.get('compensate_body_height',False)):
                from mix.motion.refinement.foot_execution_repair import height_compensation_strength
                body_v,_ = native_from_motion(model,best)
                body_sole = foot_heights(vertex_heights(body_v,ground_plane(data,model.ground_height)),
                                         model.left_foot_vertices,model.right_foot_vertices)
                compensation = height_compensation_strength(body_sole,model.last_gait_plan['height_target'],frame)
                phase_foot_range = torch.maximum(extra_foot_range,compensation)
            scale=x.new_zeros(52)
            if phase=='body':
                scale[:12]=1.;scale[0]=.4;scale[[3,6,9]]=.1
            elif phase=='feet':
                # Complete per-foot landing/pitch with root, spine and hands fixed.
                scale[[1,2,4,5,7,8,10,11]]=1.
            else:
                scale=hand_refinement_scales(model)
            if not leg_post:
                from mix.motion.gait.pelvis_relative_legs import LEG_ROTATIONS
                # A root correction moves BOTH feet even with unchanged legs.
                # Retain upper-body/hand correction, freeze root and all legs.
                scale[[0,*LEG_ROTATIONS]]=0.
            changed=(scale>0).nonzero().flatten()
            phase_iterations=min(iterations,model.revised_solver_iterations) if round8 and phase=='body' else iterations
            if phase=='body' and getattr(model,'foot_landing_repair_enabled',False):
                from mix.motion.refinement.foot_landing_repair import settings
                phase_iterations+=settings(model).extra_body_iterations
            if phase=='feet':
                from mix.motion.refinement.foot_landing_repair import settings
                phase_iterations=settings(model).foot_iterations
            for iteration in range(phase_iterations):
                base=best.detach().clone();rot=model.rotations(base)
                baseline_score,baseline,_,_=measure(base,phase)
                def proposal(angle,shift,factor):
                    out=base.clone()
                    next_rot=axis_angle_to_matrix(angle*factor*scale[None,None,:,None])@rot
                    # Apply total trust region about the original generated pose.
                    delta=matrix_to_axis_angle(next_rot@reference_rot.transpose(-1,-2))
                    limit=math.radians(model.round8_hand_trust_deg if round8 and phase=='hand' else (35 if phase=='hand' else 25))
                    if phase in ('body','feet') and getattr(model,'foot_landing_repair_enabled',False):
                        from mix.motion.refinement.foot_landing_repair import settings
                        bound=delta.new_full((1,1,52,1),limit)
                        bound[:,:,[1,2,4,5]]=math.radians(settings(model).leg_trust_deg)
                        bound[:,:,[7,8,10,11]]=math.radians(settings(model).ankle_trust_deg)
                        if 'toe_trust_deg' in model.foot_landing_repair_settings:
                            bound[:,:,[10,11]]=math.radians(settings(model).toe_trust_deg)
                        if foot_repair:
                            from mix.motion.refinement.foot_execution_repair import trust_bounds
                            bound=trust_bounds(bound,phase_foot_range,settings(model))
                        limit=bound
                    delta=model.limit_vectors(delta,limit)
                    next_rot=axis_angle_to_matrix(delta)@reference_rot
                    six=out[...,:312].reshape(B,T,52,6).clone()
                    six[:,:,changed]=matrix_to_rotation_6d(next_rot[:,:,changed])
                    out[...,:312]=six.flatten(-2)
                    if phase=='body' and leg_post:
                        translation=model.limit_vectors(base[...,322:325]+shift*factor-reference[...,322:325],.25)
                        out[...,322:325]=reference[...,322:325]+translation
                    return out
                with torch.enable_grad():
                    angle=x.new_zeros(B,T,52,3,requires_grad=True)
                    shift=x.new_zeros(B,T,3,requires_grad=True)
                    candidate=proposal(angle,shift,1.)
                    score,metrics,_,_=measure(candidate,phase)
                    # Make unused hand translation explicit for autograd.
                    objective=score.sum()+0.*shift.sum()
                    ga,gs=torch.autograd.grad(objective,(angle,shift),retain_graph=True)
                    safety=(metrics['collision'].square()+metrics['exact'].square()).sum()+0.*shift.sum()
                    ca,cs=torch.autograd.grad(safety,(angle,shift))
                    da=-ga;ds=-gs
                    # Tangential projection avoids proposing a contact update
                    # directly into the active collision constraint.
                    dot=(da*ca).sum((-1,-2))+(ds*cs).sum(-1)
                    norm=ca.square().sum((-1,-2))+cs.square().sum(-1)
                    coefficient=torch.relu(dot)/norm.clamp_min(1e-12)
                    da=da-coefficient[...,None,None]*ca;ds=ds-coefficient[...,None]*cs
                    da=model.limit_vectors(.002*da.detach(),math.radians(4. if round8 and phase=='hand' else 2.))
                    ds=model.limit_vectors(.002*ds.detach(),.01)
                    da=smooth_increment(da,frame);ds=smooth_increment(ds,frame)
                accepted=torch.zeros(B,device=x.device,dtype=torch.bool)
                for factor in (1.,.5,.125,.03125):
                    candidate=proposal(da,ds,factor)
                    score,trial,_,_=measure(candidate,phase)
                    good=(objective_improves(score,baseline_score,candidate)&~accepted
                          &acceptable(trial,optimization_reference,frame))
                    if getattr(model,'debug_closed_loop',False):
                        model.closed_loop_candidates.append(dict(phase=phase,iteration=iteration,factor=factor,
                            objective_before=baseline_score.sum(1).tolist(),objective_after=score.sum(1).tolist(),
                            accepted=good.tolist(),feedback=feedback is not None))
                    best=torch.where(good[:,None,None],candidate,best)
                    accepted|=good
                    if accepted.all():break
                changed_frames=int((((best-base).abs().amax(-1)>1e-7)*frame).sum())
                accepted_counts[phase]+=changed_frames
                if getattr(model,'debug_closed_loop',False):
                    model.closed_loop_trace.append(dict(phase=phase,iteration=iteration,accepted_frames=changed_frames,feedback=feedback is not None))
                # Identical state/direction would repeat the same failed search.
                # A later exact-feedback pass may still provide a new direction.
                if not accepted.any():break
            retain(best)

    settle_height()
    optimize(int(model.round8_solver_iterations) if round8 else model.revised_solver_iterations)
    if getattr(model,'foot_landing_repair_enabled',False) and stance_reference is not None:
        # Rebuild anchors only after landing has had a chance to occur. Never
        # force an airborne/penetrating raw foot to retain an invented anchor.
        from mix.motion.gait.root_step_stance import solver_reference
        landed_v,landed_n=native_from_motion(model,best)
        stance_reference=solver_reference(model,landed_n,data,landed_v)
    # Exact audit failures become differentiated closest-triangle constraints.
    # Retry is bounded; remaining failures remain visible in quality metrics.
    for retry in range(model.revised_exact_retries+1):
        _,_,v,_=measure(best)
        audit,new_feedback=exact_audit(v)
        exact_passes.append({k:value for k,value in audit.items() if k!='exact_per_sequence'})
        reverse_failed=False
        if shared_spacing.enabled(model):
            reverse_audit=shared_spacing.feedback(model,v,data)
            reverse_failed=bool((reverse_audit['sampled_depth']>.003).any())
        if (new_feedback is None and not reverse_failed) or retry==model.revised_exact_retries:break
        feedback=new_feedback
        before=best.clone()
        settle_height()
        optimize(max(2,int(model.round8_solver_iterations)//2) if round8 else max(2,model.revised_solver_iterations//2))
        if torch.equal(best,before):break
    if preserved_height is not None:
        before_height=best.clone()
        _,before_height_metrics,_,_=measure(best)
        proposed,height_post_metrics=swing_height_post.restore(model,best,data,preserved_height)
        _,after_height_metrics,_,_=measure(proposed)
        height_ok=acceptable(after_height_metrics,before_height_metrics,frame)&acceptable(after_height_metrics,optimization_reference,frame)
        best=torch.where(height_ok[:,None,None],proposed,before_height)
        height_post_metrics['actual_root_height_guard_rejected_actors']=int((~height_ok).sum())
    settle_height()
    # Always audit the returned pose, including height preservation and after
    # a last unsuccessful retry. Failed physical checks remain visible.
    _,metrics,v,n=measure(best)
    final_ok=acceptable(metrics,original_metrics,frame)
    retain(best)
    best=torch.where(final_ok[:,None,None],best,feasible)
    _,metrics,v,n=measure(best)
    audit,_=exact_audit(v)
    exact_reverted_frames=0
    exact_temporal_backtracks=0
    # Exact geometry supplies correction targets above and diagnostics below.
    # It never masks individual frames or restores the original sequence.
    _,aux=model._decode_smpl(best);best[...,325:]=aux.flatten(-2)
    model.last_grounding_metrics.update({'final_'+k:float(value) for k,value in model.ground_metrics(v,data).items()})
    palm=model.sparse_hands.palms(v[:,:,model.sparse_hands.ids])
    surface=palm_surface(model,v[:,:,model.sparse_hands.ids],target)
    error=(surface-target).norm(dim=-1)
    model.last_hand_metrics=dict(contact_before_final_ik_m=average(initial_surface),contact_after_final_ik_m=average(surface),
        contact_centroid_before_m=average(initial_palms),contact_centroid_after_m=average(palm),
        contact_valid_hand_frames=int(active.sum()),contact_within_2cm_rate=float(((error<.02)*active).sum()/count))
    maximum=lambda value:torch.where(frame>.5,value,0.).amax(1)
    quality_ok=(maximum(metrics['collision'])<.005)&(maximum(metrics['floor'])<.005)&(maximum(metrics['selfcollision'])<.01)
    if fit_enabled:
        if round8:
            from mix.motion.gait.contact_step_dynamics import contact_state,metrics as round8_metrics
            state=contact_state(model,v[:,:,model.sparse_hands.ids],n,data)
        else:
            state=hand_fit_state(model,v[:,:,model.sparse_hands.ids],n,data)
        fit_metrics,fit=fitting_metrics(model,state,active,audit)
        model.last_hand_metrics.update(fit_metrics)
        if round8:
            model.last_hand_metrics.update(round8_metrics(model,state,active,data))
            model.last_hand_metrics['contact_fit_excess_m']=float((torch.relu(state['distance']-model.round8_contact_tolerance_m)*active).sum()/count)
            model.last_hand_metrics['contact_palm_facing_rate']=float(((state['alignment']>=math.cos(math.radians(model.round8_contact_angle_deg)))*active).sum()/count)
            # Keep the legacy named 2.5cm metric honest; add the explicit 1cm
            # anchor metric rather than silently relabeling a threshold.
            model.last_hand_metrics['contact_patch_within_2_5cm_rate']=float(((state['distance']<=.025)*active).sum()/count)
        quality_ok&=(fit|(active<=.5)).flatten(1).all(1)
        if audit['exact_checked']:
            for b,row in enumerate(audit['exact_per_sequence']):
                quality_ok[b]&=row['hand_depth']<=model.hand_penetration_tolerance_m and not any(row['hand_uncertain_frames'])
        else:quality_ok[:]=False
    else:
        quality_ok&=torch.where(active>.5,error,0.).flatten(1).amax(1)<.05
    quality_ok&=maximum(metrics['foot']).sqrt()<.02
    quality_ok&=maximum(metrics['orientation'])<.5
    quality_ok&=maximum(metrics['upright'])<.01
    quality_ok&=maximum(metrics['gap'])<.025
    # Diagnostic verdict only; never used to select or replace the output.
    if not round9:
        weights=weight[:,1:]*weight[:,:-1]
        feet=world_points(n,data)[:,:,60:66]
        speed=((feet[:,1:]-feet[:,:-1])[...,[0,2]]*model.motion_fps).norm(dim=-1)
        sliding=(speed>.2)&(weights>.25)
        quality_ok&=~sliding.flatten(1).any(1)
    if audit['exact_checked']:
        for b,row in enumerate(audit['exact_per_sequence']):quality_ok[b]&=row['depth']<.005 and row['uncertain']==0
    else:quality_ok[:]=False
    temporal_ok=temporal_safe(metrics,original_metrics)
    def temporal_mean(values,key):
        val=values[key].mean(-1);mask=values['triple']
        return float((val*mask).sum()/mask.sum().clamp_min(1))
    model.last_closed_loop_metrics=dict(quality_pass_rate=float(quality_ok.float().mean()),unresolved_sequences=int((~quality_ok).sum()),
        exact_checked_rate=float(audit['exact_checked']),exact_collision_max_m=float(audit['exact_collision_max_m']),
        uncertain_near_vertices=float(audit['uncertain_near_vertices']),collision_max_m=float(maximum(metrics['collision']).max()),
        floor_max_m=float(maximum(metrics['floor']).max()),selfcollision_max_m=float(maximum(metrics['selfcollision']).max()),
        accepted_body_frames=accepted_counts['body'],accepted_hand_frames=accepted_counts['hand'],accepted_foot_frames=accepted_counts['feet'],exact_feedback_passes=max(0,len(exact_passes)-1),
        exact_reverted_frames=exact_reverted_frames,exact_temporal_backtracks=exact_temporal_backtracks,
        correction_hard_veto_enabled=False,temporal_guard_diagnostic_only=True,
        temporal_guard_pass_rate=float(temporal_ok.float().mean()),
        raw_root_axis_acceleration_mps2=temporal_mean(original_metrics,'root_acceleration'),
        final_root_axis_acceleration_mps2=temporal_mean(metrics,'root_acceleration'),
        raw_joint_acceleration_mps2=temporal_mean(original_metrics,'joint_acceleration'),
        final_joint_acceleration_mps2=temporal_mean(metrics,'joint_acceleration'),
        raw_angular_acceleration_radps2=temporal_mean(original_metrics,'angular_acceleration'),
        final_angular_acceleration_radps2=temporal_mean(metrics,'angular_acceleration'))
    if round9:
        model.last_closed_loop_metrics.update(leg_preservation_enabled=True,
            leg_relative_correction_rms_m=float((metrics['foot']*frame).sum().div(frame.sum().clamp_min(1)).sqrt()))
    else:
        model.last_closed_loop_metrics.update(stance_frames=int(stance.any(-1).sum()),
            sliding_pair_rate=float(sliding.sum()/(weights>.25).sum().clamp_min(1)))
    if getattr(model,'foot_landing_repair_enabled',False):
        from mix.motion.refinement.foot_landing_repair import per_foot_terms,settings
        from mix.motion.gait.root_step_stance import points
        repair=settings(model);wp=world_points(n,data);gaps=[];pitches=[]
        ground=torch.as_tensor(data.get('ground_height',model.ground_height),device=x.device,dtype=x.dtype)
        ground=torch.broadcast_to(ground.reshape(-1,1) if ground.ndim==1 else ground,frame.shape)
        for b in range(B):
            per=per_foot_terms(points(wp[b])[:,:,:3,1]-ground[b,:,None,None],
                model.last_gait_plan['state'][b].argmax(-1),tolerance=repair.landing_tolerance_m,
                toe_tolerance=repair.toe_tolerance_m)
            gaps.append((per['planted_gap_m']*frame[b,:,None]).amax())
            pitches.append((per['toe_excess_m']*frame[b,:,None]).amax())
        max_gap=float(torch.stack(gaps).amax());max_pitch=float(torch.stack(pitches).amax())
        model.last_closed_loop_metrics.update(per_foot_landing_enabled=True,
            planted_marker_excess_max_m=max_gap,toe_above_heel_excess_max_m=max_pitch)
        if repair.swing_clearance_weight:
            from mix.motion.objectives.grounding import ground_plane,vertex_heights,foot_heights
            from mix.motion.refinement.foot_landing_repair import swing_clearance
            true_sole=foot_heights(vertex_heights(v,ground_plane(data,model.ground_height)),
                                  model.left_foot_vertices,model.right_foot_vertices)
            phase_labels=model.last_gait_plan['state'].argmax(-1)
            _,deficit=swing_clearance(true_sole,phase_labels,frame,repair.swing_clearance_m,continuous=repair.continuous_clearance,decay_lowering=repair.continuous_lowering)
            rising=(phase_labels==1)&(frame[...,None]>.5)
            count_rising=int(rising.sum())
            model.last_closed_loop_metrics.update(swing_sole_clearance_enabled=True,
                swing_sole_target_m=repair.swing_clearance_m,swing_foot_frames=count_rising,
                swing_clearance_pass_rate=float((deficit[rising]<=1e-4).float().mean()) if count_rising else None,
                swing_clearance_shortfall_max_m=float(deficit.amax()),
                swing_clearance_shortfall_mean_m=float(deficit[rising].mean()) if count_rising else None)
            if repair.continuous_clearance:
                # Keep literal 6cm success separate from the ramp target; a
                # smoother target must never inflate the old pass metric.
                model.last_closed_loop_metrics.update(clearance_target_is_continuous=True,
                    full6cm_predicted_rising_pass_rate=float((true_sole[rising]>=repair.swing_clearance_m-1e-4).float().mean()) if count_rising else None)
            # Report failure honestly; never silently replace the generated
            # motion or shift its root to manufacture a pass.
            if float(deficit.amax())>1e-4:
                model.last_closed_loop_metrics['quality_pass_rate']=0.
                model.last_closed_loop_metrics['unresolved_sequences']=B
        if max_gap>.01 or max_pitch>.01:
            model.last_closed_loop_metrics['quality_pass_rate']=0.
            model.last_closed_loop_metrics['unresolved_sequences']=B
    if stance_reference is not None:
        from mix.motion.gait.root_step_stance import audit as stance_audit
        raw_stance=stance_audit(model,initial_n,data,stance_reference)
        final_stance=stance_audit(model,n,data,stance_reference)
        model.last_closed_loop_metrics.update({'raw_'+k:v for k,v in raw_stance.items()})
        model.last_closed_loop_metrics.update({'final_'+k:v for k,v in final_stance.items()})
        stance_ok=(final_stance['support_anchor_max_xz_m']<=.01 and
            final_stance['support_speed_p95_mps']<=.05 and final_stance['foot_high_frequency_p95_m']<=.003)
        model.last_closed_loop_metrics.update(stance_constraint_enabled=True,
            stance_stationary_and_jitter_passed=stance_ok,
            stance_schedule_from_generated_root=not getattr(model,'learned_gait_enabled',False),
            stance_schedule_from_learned_head=getattr(model,'learned_gait_enabled',False))
        if not stance_ok:
            model.last_closed_loop_metrics['quality_pass_rate']=0.
            model.last_closed_loop_metrics['unresolved_sequences']=B
    if swing_mask is not None:
        from mix.motion.gait.swing import foot_geometry
        _, before_height = foot_geometry(world_points(initial_n, data))
        _, after_height = foot_geometry(world_points(n, data))
        before_height -= before_height.amin(-1, keepdim=True)
        after_height -= after_height.amin(-1, keepdim=True)
        model.last_closed_loop_metrics.update(
            swing_preservation_enabled=True,
            inferred_swing_foot_frames=int(swing_mask.sum()),
            swing_suppression_m=float((torch.relu(before_height-after_height)*swing_mask).sum()/swing_mask.sum().clamp_min(1)))
    model.last_exact_feedback_trace=exact_passes
    model.last_closed_loop_metrics.update(height_post_metrics)
    if shared_spacing.enabled(model):
        reverse_audit=shared_spacing.feedback(model,v,data)
        reverse_max=float(reverse_audit['sampled_depth'].max())
        model.last_closed_loop_metrics.update(reciprocal_body_enabled=True,
            reciprocal_body_depth_max_m=reverse_max,
            reciprocal_body_penetrating_frames=int((reverse_audit['sampled_depth']>.003).sum()),
            reciprocal_body_object_samples=model.unified_body_spacing_settings['object_samples'])
        if reverse_max>.003:
            model.last_closed_loop_metrics['quality_pass_rate']=0.
            model.last_closed_loop_metrics['unresolved_sequences']=B
    model.last_closed_loop_metrics.update(actual_root_reach_enabled=True,
        actual_root_reach_before_max_m=float(original_metrics['actual_reach'].max()),
        actual_root_reach_after_max_m=float(metrics['actual_reach'].max()),
        actual_root_candidate_guard=True,physical_candidate_guard=True,
        correction_hard_veto_enabled=True,actual_root_solver_variant='v5b_smooth_root_follow',
        actual_root_solver_weight=float(model.actual_root_solver_weight),
        v5_initial_guard_rejected_actors=int((~initial_ok).sum()),
        v5_final_guard_rejected_actors=int((~final_ok).sum()),
        v5_pair_depth_max_m=float(metrics['v5_pair_depth'].max()),
        v5_stance_foot_tilt_max_deg=float(metrics['v5_foot_tilt'].max()),
        v5_temporal_admission_enabled=True, temporal_guard_diagnostic_only=False,
        v5b_feasible_pair_found=feasible_found.tolist(),
        v5b_root_follow={k:v for k,v in model.last_root_follow_metrics.items() if not torch.is_tensor(v)})
    return best.detach()
