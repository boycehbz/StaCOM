"""SMPL-X statistical hand prior + surface fitting, explicitly pseudo labels.

Fits independent shoulder/elbow/wrist rotations to frozen predicted anchors;
finger PCA coefficients to local surface samples. No claim of measured grasp GT.
"""
import torch
from utils.body import palm_frames
from utils.rotation_conversions import axis_angle_to_matrix,matrix_to_axis_angle


def fit_grasp_labels(body, sample, predicted, iterations=40):
    device=next(body.buffers()).device
    data={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in sample.items()}
    T=data['pose'].shape[0]
    frame=data['frame_valid']>.5
    active=(predicted['valid'].to(device).reshape(T,2)>.5)&frame[:,None]
    target=predicted['points'].to(device).reshape(T,2,3)
    normals=predicted['normals'].to(device).reshape(T,2,3)
    original=data['pose'].reshape(T,22,3)
    base=axis_angle_to_matrix(original)
    beta=data['betas'].reshape(T,10);trans=data['trans'].reshape(T,3)
    delta=torch.zeros(T,22,3,device=device,requires_grad=True)
    coefficients=torch.zeros(T,2,6,device=device,requires_grad=True)
    prior=body.hand_mean[None].expand(T,-1,-1)
    optimizer=torch.optim.Adam([delta,coefficients],lr=.04)
    arm_mask=torch.zeros(T,22,1,device=device)
    arm_mask[:,[13,16,18,20]]=active[:,0,None,None].float()
    arm_mask[:,[14,17,19,21]]=active[:,1,None,None].float()
    surface=data['obj_points'][0,:,:3]
    surface_normals=data['obj_points'][0,:,3:]
    obj=data['obj_pose'][0]
    surface=(surface-obj[:3,3])@obj[:3,:3]
    surface_normals=surface_normals@obj[:3,:3]
    # Restrict finger attraction to nearby surface patches for each anchor.
    with torch.no_grad():
        near=torch.cdist(target.reshape(-1,3),surface).topk(48,largest=False).indices.reshape(T,2,48)
        patches=surface[near];patch_normals=surface_normals[near]
    def decode():
        rotated=axis_angle_to_matrix(delta*arm_mask)@base
        hands=prior+torch.einsum('thc,hcd->thd',coefficients*active[...,None],body.hand_components)
        pose=torch.cat((matrix_to_axis_angle(rotated).flatten(1),hands.flatten(1)),-1)
        out=body.output(beta,pose,trans)
        return pose,out
    with torch.no_grad():
        _,initial=decode()
        before=(initial.joints[:,[28,43]]-target).norm(dim=-1)
    best_score=torch.full((T,2),float('inf'),device=device)
    best_delta=delta.detach().clone();best_coefficients=coefficients.detach().clone()
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        pose,out=decode()
        palms=out.joints[:,[28,43]]
        reach=(palms-target).square().sum(-1)
        tips=out.vertices[:,body.tip_vertices].reshape(T,2,5,3)
        distances=torch.cdist(tips.reshape(-1,5,3),patches.reshape(-1,48,3)).reshape(T,2,5,48)
        nearest,ids=distances.min(-1)
        xyz=patches.gather(2,ids[...,None].expand(-1,-1,-1,3))
        n=patch_normals.gather(2,ids[...,None].expand(-1,-1,-1,3))
        signed=((tips-xyz)*n).sum(-1)
        # Surface support, not a universal fist: thumb plus closest two fingers.
        tip_loss=nearest[...,0].square()+nearest[...,1:].topk(2,largest=False).values.square().mean(-1)
        penetration=torch.relu(-signed-.003).square().mean(-1)
        normal=palm_frames(out.joints[None])[0,...,2]
        # Either sign is accepted: local scan normals and palm winding can vary.
        orientation=1-(normal*normals).sum(-1).square().clamp(0,1)
        prior_penalty=coefficients.square().mean(-1)
        score=100*reach+10*tip_loss+30*penetration+.02*orientation+.015*prior_penalty
        loss=(score*active).sum()/active.sum().clamp_min(1)
        loss+=.02*(delta.square()*arm_mask).sum()/arm_mask.sum().clamp_min(1)
        if T>1:
            mask=(frame[1:]&frame[:-1]).float()
            loss+=.02*((coefficients[1:]-coefficients[:-1]).square().mean((1,2))*mask).mean()
            loss+=.02*((delta[1:]-delta[:-1]).square().mean((1,2))*mask).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite pseudo-label objective')
        with torch.no_grad():
            improved=(score<best_score)&active
            best_score=torch.where(improved,score,best_score)
            for h,ids_arm in enumerate(([13,16,18,20],[14,17,19,21])):
                best_delta[:,ids_arm]=torch.where(improved[:,h,None,None],delta[:,ids_arm],best_delta[:,ids_arm])
            best_coefficients=torch.where(improved[...,None],coefficients,best_coefficients)
        loss.backward();torch.nn.utils.clip_grad_norm_([delta,coefficients],10);optimizer.step()
        with torch.no_grad():
            coefficients.clamp_(-2,2)
            length=delta.norm(dim=-1,keepdim=True).clamp_min(1e-8)
            delta.mul_((1.05/length).clamp(max=1))
    with torch.no_grad():
        delta.copy_(best_delta);coefficients.copy_(best_coefficients)
        pose,out=decode()
        after=(out.joints[:,[28,43]]-target).norm(dim=-1)
        tips=out.vertices[:,body.tip_vertices].reshape(T,2,5,3)
        nearest=torch.cdist(tips.reshape(-1,5,3),patches.reshape(-1,48,3)).amin(-1).reshape(T,2,5)
        # A single nearby finger is not sufficient evidence of grasp support.
        # Require the thumb and at least two other fingers on the local patch.
        supported=(nearest[...,0]<.04)&((nearest[...,1:]<.04).sum(-1)>=2)
        confidence=(after<.05)&(after<=before+1e-5)&supported&frame[:,None]
        accepted=confidence&active
        # Unsuccessful IK must not replace recorded body motion with bad fits.
        for h,ids_arm in enumerate(([13,16,18,20],[14,17,19,21])):
            delta[:,ids_arm]*=confidence[:,h,None,None]
        coefficients*=confidence[...,None]
        pose,out=decode()
        joints=torch.cat((body.halpe_regressor@out.vertices,out.joints[:,25:55],out.vertices[:,body.tip_vertices]),1)
        # Non-contact hand targets are explicitly the relaxed statistical prior.
        labels=(confidence|~active)&frame[:,None]
        pose*=frame[:,None];joints*=frame[:,None,None]
    metrics={'active_hand_frames':int(active.sum()),'accepted_contact_hand_frames':int((confidence&active).sum()),
        'before_mean_m':float(before[active].mean()) if active.any() else None,
        'fitted_mean_m':float(after[active].mean()) if active.any() else None,
        'accepted_palm_mean_m':float(after[accepted].mean()) if accepted.any() else None,
        'accepted_palm_max_m':float(after[accepted].max()) if accepted.any() else None,
        'accepted_thumb_distance_max_m':float(nearest[...,0][accepted].max()) if accepted.any() else None,
        'accepted_second_finger_distance_max_m':float(nearest[...,1:].sort(-1).values[...,1][accepted].max()) if accepted.any() else None,
        'acceptance':'palm < 5cm and no worse; thumb plus two other tips < 4cm from local surface samples',
        'finger_std_rad':float(pose[:,66:].std()),'label_source':'statistical_prior_and_geometry_pseudo'}
    return {'pose':pose[:,None].cpu().numpy(),'joints':joints.cpu().numpy(),
            'hand_label_valid':labels.float().cpu().numpy()},metrics
