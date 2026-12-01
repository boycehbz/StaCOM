import torch

import torch.nn.functional as F

from utils.body import native_from_motion,palm_frames

from utils.distance import collision_values,self_collision

from utils.foot_geometry import raw_rotations

from mix.motion.pair.thin_object import build,depth

from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_rotation_6d

def refine(model,motion,data,iterations=240):
    base=motion.detach();rot=raw_rotations(base);valid=data['frame_valid']
    active=data['contact_valid'].reshape(*valid.shape,2).detach()
    target=data['contact_points'].reshape(*valid.shape,2,3).detach()
    normals=F.normalize(data['contact_normals'].reshape(*valid.shape,2,3),dim=-1).detach()
    ids=torch.unique(torch.cat((model.object_penetration_vertices,model.sparse_hands.ids)))
    handids=model.sparse_hands.ids;side=model.sparse_hands.side
    thin=build(data,motion);joints=[3,6,9,13,14,16,17,18,19,20,21]
    # Preserve the generated collar motion. Freezing wrists while permitting
    # collar rotation transferred palm compensation into the whole shoulder.
    # Wrists can now make small, regularized corrections; no world-palm lock.
    weights=base.new_tensor([0.,0.,0.,0.,0.,1.4,1.4,1.,1.,.5,.5])
    natural_arms=bool(getattr(model,'natural_arm_v18_enabled',False) and getattr(model,'natural_arm_v18_refine',False))
    upper_v21=bool(getattr(model,'upper_body_v21_enabled',False))
    if natural_arms:
        from mix.motion.pair.natural_arm import bounded_correction,admission as prior_admission,reduce_arms
        prior=model.natural_arm_prior
        reference_score=prior.score(rot).detach()
        correction_limits=prior.correction_limits(joints)
        rejected_candidates=0
    with torch.no_grad():
        v0,n0=native_from_motion(model,base)
        from mix.motion.pair.arm_reference import gates
        dominant=model.smpl.model.lbs_weights.argmax(-1)
        arm_depth=[]
        for group in ([13,16,18,20]+list(range(25,40)),[14,17,19,21]+list(range(40,55))):
            arm_ids=torch.where(torch.isin(dominant,dominant.new_tensor(group)))[0][::3]
            collision,_=collision_values(v0[:,:,arm_ids],data,tolerance=.001)
            arm_depth.append(collision.amax(-1))
        admission=gates(active,valid,torch.stack(arm_depth,-1))
        if upper_v21:
            from mix.motion.refinement.upper_body import surface_reference,surface_depth,surface_loss
            surface=surface_reference(model,v0,data)
            body_depth=surface_depth(v0,data,surface).amax(-1)
            admission=torch.maximum(admission,gates(active*0,valid,body_depth))
        body_gate=admission.amax(-1);left=admission[:,:,0];right=admission[:,:,1]
        gate=torch.stack([body_gate,body_gate,body_gate,left,right,left,right,left,right,left,right],-1)
        reference_velocity=rot[:,1:,joints]-rot[:,:-1,joints]
        attachment=[]
        from mix.motion.gait.toe_heel_integrated import segments
        for s in (0,1):
            subset=handids[getattr(model.sparse_hands,'palm_'+str(s))];chosen=torch.zeros_like(valid,dtype=torch.long)+subset[0]
            for b,a,z in segments(active[:,:,s]*valid):
                error=(v0[b,a:z,subset]-target[b,a:z,s,None]).square().sum(-1).mean(0)
                chosen[b,a:z]=subset[error.argmin()]
            attachment.append(chosen)
        attachment=torch.stack(attachment,-1)
    bi=torch.arange(len(base),device=base.device)[:,None,None];ti=torch.arange(base.shape[1],device=base.device)[None,:,None]
    with torch.enable_grad():
        # Corrections vary on a six-frame clock, not independently every frame.
        # Generated fine motion is retained in the base rotations.
        knots=max(2,(base.shape[1]+5)//6)
        variable=torch.zeros(len(base),knots,len(joints)*3,device=base.device,requires_grad=True)
        optimizer=torch.optim.Adam([variable],lr=.015)
        best=base.clone();best_loss=float('inf');trace=[];feedback=None;audits=[]
        for iteration in range(iterations):
            # Settle the coupled chain after the exact-collision refresh;
            # a constant large Adam step oscillated between competing terms.
            optimizer.param_groups[0]['lr']=.015 if iteration<120 else .005 if iteration<180 else .0015
            optimizer.zero_grad(set_to_none=True)
            from mix.motion.pair.arm_reference import correction_curve
            curve=correction_curve(variable,base.shape[1]).reshape(*base.shape[:2],len(joints),3)
            if natural_arms:
                angle=bounded_correction(curve,gate,weights,correction_limits)
            else:
                angle=torch.tanh(curve)*weights[None,None,:,None]*gate[...,None]
            matrix=axis_angle_to_matrix(angle)@rot[:,:,joints]
            six=base[...,:312].reshape(*base.shape[:2],52,6).clone();six[:,:,joints]=matrix_to_rotation_6d(matrix)
            candidate=torch.cat((six.flatten(-2),base[...,312:]),-1)
            vertices,native=native_from_motion(model,candidate)
            if iteration in (0,120):
                from mix.motion.gait.collision_feedback import audit_with_feedback
                with torch.no_grad():
                    audit,feedback=audit_with_feedback(vertices.detach(),data,handids,hand_sides=side)
                audits.append(dict(iteration=iteration,depth_m=audit['exact_collision_max_m']))
                best_loss=float('inf')
            contact_error=(vertices[bi,ti,attachment]-target-.004*normals).square().sum(-1)
            hand_count=(active*valid[...,None]).sum(1)
            by_hand=(contact_error*active*valid[...,None]).sum(1)/hand_count.clamp_min(1)
            contact=(by_hand*(hand_count>0)).sum()/(hand_count>0).sum().clamp_min(1)
            peak=(contact_error*active*valid[...,None]).amax(1)
            contact=contact+.3*(peak*(hand_count>0)).sum()/(hand_count>0).sum().clamp_min(1)
            facing=palm_frames(native)[...,2]*model.palm_normal_sign[None,None,:,None]
            orientation=(F.relu(.7+(facing*normals).sum(-1)).square()*active).sum()/active.sum().clamp_min(1)
            exterior=[]
            for s in (0,1):
                patch=vertices[:,:,handids[getattr(model.sparse_hands,'palm_'+str(s))]]
                exterior.append(F.relu(.002-((patch-target[:,:,s,None])*normals[:,:,s,None]).sum(-1)).square().mean(-1))
            exterior=(torch.stack(exterior,-1)*active).sum()/active.sum().clamp_min(1)
            penetration,_=collision_values(vertices[:,:,ids],data,tolerance=.001)
            collision=penetration.square().mean()+penetration.amax(-1).square().mean()
            thin_depth=depth(vertices[:,:,handids],data,thin,clearance=0.)
            thin_collision=thin_depth.square().mean()+thin_depth.amax(-1).square().mean()
            relative=native[:,:,:22]-native[:,:,:1]
            fourth=torch.diff(relative,n=4,dim=1)
            rotation_fourth=torch.diff(matrix,n=4,dim=1)
            upper=[3,6,9,12,13,14,15,16,17,18,19,20,21]
            continuity=fourth[:,:,upper].square().sum(-1).mean()
            selfdepth=self_collision(native)
            pose=(angle.square()).mean()
            from mix.motion.pair.arm_reference import elbow_plane_deviation
            plane_error=elbow_plane_deviation(rot[:,:,[18,19]],angle[:,:,[7,8]])
            # V21 adds actual torso-surface clearance. Do not simultaneously
            # force the arm to stay in a generated bend plane that routes it
            # through that torso; keep a soft reference and the existing
            # wrist/dynamics terms, with explicit per-hand contact validation.
            contact_weight=60000 if upper_v21 else 24000
            plane_weight=30 if upper_v21 else 200
            loss=contact_weight*contact+18000*collision+18000*thin_collision+2000*continuity+2*rotation_fourth.square().mean()+20*pose+50*selfdepth.square().mean()
            loss=loss+plane_weight*plane_error.square().sum(-1).mean()+plane_weight*.25*plane_error.square().sum(-1).amax(1).mean()
            loss=loss+5*orientation+12000*exterior
            if upper_v21:
                body_depth=surface_depth(vertices,data,surface)
                loss=loss+8*surface_loss(body_depth,valid)
            from mix.motion.refinement.arm_chain import chain_costs
            chain=chain_costs(native,matrix,rot,angle,valid)
            loss=loss+.2*chain['acceleration']+.02*chain['acceleration_peak']
            loss=loss+500*chain['correction_velocity']+10000*chain['correction_acceleration']
            loss=loss+300*chain['reverse']+100*chain['wrist']
            # Lower-order derivatives control pose velocity as well as rapid
            # oscillation. Four-frame differences alone permit large bends.
            velocity=torch.diff(matrix,dim=1)
            acceleration=torch.diff(matrix,n=2,dim=1)
            loss=loss+30*(velocity-reference_velocity).square().mean()+300*acceleration.square().mean()
            # Bound isolated angular bursts too: a single wrist flip can be
            # hidden by averaging smooth frames/joints in a long sequence.
            # Frobenius chord of a 20-degree SO(3) increment is ~0.49115.
            burst=F.relu(velocity.square().sum((-1,-2)).clamp_min(1e-12).sqrt()-.49115).square()
            loss=loss+3000*burst.mean()+300*burst.amax(1).mean()
            accel_burst=F.relu(acceleration.square().sum((-1,-2)).clamp_min(1e-12).sqrt()-.75).square()
            loss=loss+300*accel_burst.amax(1).mean()
            if feedback is not None:
                from mix.motion.gait.collision_feedback import feedback_depth
                exact_depth=feedback_depth(vertices,data,feedback)
                loss=loss+30000*exact_depth.square().mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite V11 contact objective')
            admissible=True
            if natural_arms:
                candidate_score=prior.score(raw_rotations(candidate))
                admissible,excess=prior_admission(candidate_score,reference_score,valid)
                # Same train-derived envelope as learning; correction cannot
                # buy better contact by leaving it, even if weighted cost falls.
                loss=loss+500*reduce_arms(excess.square(),valid)
                loss=loss+8*reduce_arms(torch.relu(candidate_score-1).square(),valid)
                rejected_candidates+=int(not admissible)
            if admissible and float(loss)<best_loss:best_loss=float(loss);best=candidate.detach().clone()
            loss.backward();torch.nn.utils.clip_grad_norm_([variable],10.);optimizer.step()
            if iteration%30==0:trace.append(dict(iteration=iteration,loss=float(loss),contact_m=float(contact.sqrt()),collision_peak_m=float(penetration.max())))
    model.last_v11_execution['upper_refine']=dict(wrist_local_motion_preserved=False,collar_local_motion_preserved=True,whole_arm_acceleration_enabled=True,wrist_reference_soft_penalty=True,elbow_plane_reference='generated_local_motion_soft_penalty',correction_knots=knots,reference='generated_before_contact',iterations=iterations,trace=trace,exact_feedback_audits=audits,best_objective=best_loss,
        root_and_legs_unchanged=bool(torch.equal(best[...,322:325],base[...,322:325]) and all(torch.equal(best[...,j*6:(j+1)*6],base[...,j*6:(j+1)*6]) for j in (0,1,2,4,5,7,8,10,11))))
    if natural_arms:
        final_score=prior.score(raw_rotations(best)).detach()
        accepted,_=prior_admission(final_score,reference_score,valid)
        if not accepted:raise RuntimeError('Natural arm envelope violated after contact solve')
        model.last_v11_execution['upper_refine']['natural_arm_v18']=dict(
            enabled=True,reference_envelope_max_by_actor_hand=(reference_score*valid[...,None]).amax(1).tolist(),
            final_envelope_max_by_actor_hand=(final_score*valid[...,None]).amax(1).tolist(),
            correction_budget_deg=(correction_limits*180/torch.pi).tolist(),
            rejected_candidates=rejected_candidates,empirical_envelope_passed=accepted,
            anatomical_quality_approved=False,contact_success_requires_separate_audit=True)
    if getattr(model,'contact_priority_v19_enabled',False):
        from mix.motion.pair.contact_priority import refine as contact_priority_refine
        best=contact_priority_refine(model,best,data,base,
            iterations=int(getattr(model,'contact_priority_v19_iterations',80)))
    if upper_v21:
        from mix.motion.refinement.upper_body import settle_contacts
        best=settle_contacts(model,best,data)
        model.last_v11_execution['upper_refine']['torso_surface_clearance']=dict(
            enabled=True,free_contact_collision_admission=True,
            before_depth_m_by_actor_hand_body=surface_depth(v0,data,surface).amax(1).tolist(),
            after_depth_m_by_actor_hand_body=surface_depth(native_from_motion(model,best)[0],data,surface).amax(1).tolist())
    return best
