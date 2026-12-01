import numpy as np

import torch

from torch import nn

from mix.paths import DATA_FOLDER, halpe_regressor_path
from utils.smplx.body_models import SMPLX

from utils.smplx.vertex_ids import vertex_ids

from utils.smplx_joints import SMPLXJointDecoder

from utils.rotation_conversions import (axis_angle_to_matrix, matrix_to_axis_angle,
    rotation_6d_to_matrix, matrix_to_rotation_6d)

TIP_NAMES = tuple(h + f for h in ('l', 'r') for f in ('thumb','index','middle','ring','pinky'))

HAND_LOSSES = ('hand_reach', 'hand_rotation', 'hand_joint', 'hand_velocity', 'hand_orientation')

class HandSMPLXModel(nn.Module):
    def __init__(self, device='cpu', model_path=str(DATA_FOLDER / 'SMPLX_NEUTRAL.pkl'), *, halpe_regressor=None):
        super().__init__()
        self.model_type = 'smplx'
        self.model = SMPLX(model_path, ext='pkl', use_pca=False, num_pca_comps=6)
        self.faces = self.model.faces
        if halpe_regressor is None:
            halpe_regressor = torch.from_numpy(np.load(halpe_regressor_path()))
        if halpe_regressor.shape != (26, len(self.model.v_template)):
            raise ValueError(f'Unexpected SMPL-X Halpe regressor shape: {tuple(halpe_regressor.shape)}')
        self.register_buffer('halpe_regressor', halpe_regressor.to(dtype=self.model.v_template.dtype))
        self.register_buffer('tip_vertices', torch.tensor([vertex_ids['smplx'][k] for k in TIP_NAMES]))
        self.register_buffer('hand_components', torch.from_numpy(np.stack([
            self.model.np_left_hand_components, self.model.np_right_hand_components])).float())
        self.joint_decoder = SMPLXJointDecoder(self.model)
        extra = self.model.vertex_joint_selector.extra_joints_idxs.tolist()
        self.register_buffer('tip_joint_indices', torch.tensor([
            55 + extra.index(int(i)) for i in self.tip_vertices]), persistent=False)
        self.fast_joints = True
        self.register_load_state_dict_post_hook(self._refresh_joint_decoder)
        self.requires_grad_(False)
        self.to(device)

    @staticmethod
    def _refresh_joint_decoder(module, incompatible_keys):
        module.joint_decoder.refresh(module.model)

    @property
    def hand_mean(self):
        return torch.stack((self.model.left_hand_mean, self.model.right_hand_mean))

    def output(self, betas, pose, trans):
        if pose.shape[-1] != 156:
            raise ValueError('Round4 requires 156 axis-angle values (body66 + hands90)')
        # The library adds mean poses internally. Subtract once so supplied
        # hand rotations retain explicit absolute semantics in every consumer.
        return self.model(betas=betas, global_orient=pose[:, :3], body_pose=pose[:, 3:66],
            left_hand_pose=pose[:, 66:111]-self.model.left_hand_mean,
            right_hand_pose=pose[:, 111:156]-self.model.right_hand_mean,
            transl=trans, return_verts=True)

    def forward(self, betas, thetas, trans, gR=None, halpe=False, joints_only=False):
        if (joints_only and self.fast_joints and not self.model.use_face_contour
                and self.model.joint_mapper is None):
            if thetas.shape[-1] != 156:
                raise ValueError('Round4 requires 156 axis-angle values')
            return self.joint_decoder(self.model, betas, thetas, trans)
        output = self.output(betas, thetas, trans)
        if joints_only:
            return output.joints
        joints = output.joints
        if halpe:
            joints = self.auxiliary_joints(output)
        return output.vertices, joints

    def auxiliary_joints(self, output):
        return torch.cat((self.halpe_regressor @ output.vertices,
                          output.joints[:, 25:55], output.vertices[:, self.tip_vertices]), dim=1)

def init_hand_training(model, config):
    model.hand_loss_names = HAND_LOSSES
    for name, default in zip(HAND_LOSSES, (200., 10., 30., 5., 2.)):
        setattr(model, name+'_weight', float(getattr(config,name+'_weight',default)))
    model.hand_final_iterations = int(getattr(config,'hand_final_iterations',24))
    model.hand_final_max_angle = float(getattr(config,'hand_final_max_angle_deg',30.))
    # Opt in for new experiments; old checkpoints retain their exact sampler.
    model.hand_final_use_joint_scales = bool(getattr(config, 'hand_final_use_joint_scales', False))
    model.last_hand_metrics = {}

def native_from_motion(model, x, vertices=True):
    shape = x.shape[:2]
    pose = matrix_to_axis_angle(model.rotations(x)).reshape(-1,model.pose_axis_dim)
    betas = x[...,model.pose_dim:model.pose_dim+10].reshape(-1,10)
    trans = x[...,model.pose_dim+10:model.param_dim].reshape(-1,3)
    if not vertices:
        native = model.smpl(betas, pose, trans, joints_only=True)
        return None, native.reshape(*shape,-1,3)
    out = model.smpl.output(betas, pose, trans)
    return (out.vertices.reshape(*shape,-1,3),out.joints.reshape(*shape,-1,3))

def palm_frames(native):
    # Orthonormal palm frame: wrist->middle MCP and index->pinky span.
    middle = native[:,:,[28,43]] - native[:,:,[20,21]]
    span = native[:,:,[34,49]] - native[:,:,[25,40]]
    forward = torch.nn.functional.normalize(middle,dim=-1)
    side = torch.nn.functional.normalize(span-(span*forward).sum(-1,keepdim=True)*forward,dim=-1)
    return torch.stack((forward,side,torch.cross(forward,side,dim=-1)),dim=-1)

def hand_training_losses(model, x, gt, data, t, target_native=None, physical_native=None):
    # Prevent changing body shape or auxiliary points to fake physical reach.
    shape_start = model.pose_dim
    real = torch.cat((x[...,:shape_start],x[...,shape_start:shape_start+10].detach(),
                      x[...,shape_start+10:]),-1)
    fast = model.smpl.fast_joints
    if physical_native is None:
        verts,native = native_from_motion(model,real,vertices=not fast)
    else:
        native=physical_native
        fast=True
    with torch.no_grad():
        if target_native is None:
            gv,gn = native_from_motion(model,gt,vertices=not fast)
        else:
            gn = target_native
    frame = data['frame_valid'].to(x)
    active = (data['contact_valid'].squeeze(2)>.5).to(x)*frame[...,None]
    confidence = data['hand_label_valid'].to(x)*frame[...,None]
    def reduce(value,mask):
        weight=model.time_weight(t).reshape(x.shape[0],*([1]*(value.ndim-1)))
        return (value*mask*weight).sum()/mask.sum().clamp_min(1)
    palms=native[:,:,[28,43]]
    reach=(palms-data['contact_points'].squeeze(2)).square().sum(-1)
    rot=model.rotations(x)[:,:,22:].reshape(*x.shape[:2],2,15,3,3)
    target=model.rotations(gt)[:,:,22:].reshape_as(rot)
    fingertips=(native[:,:,model.smpl.tip_joint_indices] if fast else
                verts[:,:,model.smpl.tip_vertices]).reshape(*x.shape[:2],2,5,3)
    gt_tips=(gn[:,:,model.smpl.tip_joint_indices] if fast or target_native is not None else
             gv[:,:,model.smpl.tip_vertices]).reshape_as(fingertips)
    # Relative hand geometry supplements global auxiliary supervision.
    rel=fingertips-native[:,:,[20,21],None]
    gt_rel=gt_tips-gn[:,:,[20,21],None]
    pair=confidence[:,1:]*confidence[:,:-1]
    values={
        'hand_reach':reduce(reach,active),
        'hand_rotation':reduce((rot-target).square().sum((-1,-2)).mean(-1)/8,confidence),
        'hand_joint':reduce((rel-gt_rel).abs().mean((-1,-2)),confidence),
        'hand_velocity':reduce(((rel[:,1:]-rel[:,:-1])-(gt_rel[:,1:]-gt_rel[:,:-1])).abs().mean((-1,-2)),pair),
        'hand_orientation':reduce((palm_frames(native)-palm_frames(gn)).square().mean((-1,-2)),confidence*active),
    }
    return {name+'_loss':values[name]*getattr(model,name+'_weight') for name in HAND_LOSSES}

def final_contact_refinement(model, x, data):
    """Contact IK after grounding, with framewise acceptance and floor checks.

    Uses only supplied contacts and generated motion. No pseudo/GT targets.
    Root, legs, body shape, and finger rotations are fixed; root/foot positions
    stay unchanged. Reject upper-body updates that introduce floor penetration.
    """
    active=(data['contact_valid'].squeeze(2)>.5)* (data['frame_valid']>.5)[...,None]
    if not active.any() or model.hand_final_iterations <= 0:
        return x
    from mix.motion.objectives.grounding import ground_plane, vertex_heights
    ref=x.detach(); base=model.rotations(ref).detach()
    delta=torch.zeros_like(base[...,0]); scales=model.contact_joint_scales.to(x)
    allowed=(scales>0).to(x)[None,None,:,None]
    # Previously positive scales became a binary mask, giving spine=.2 the
    # same 30-degree allowance as an arm. Respect magnitudes in the new mode.
    refinement_scales = scales[None,None,:,None] if getattr(model, 'hand_final_use_joint_scales', False) else allowed
    upper_bound=np.deg2rad(model.hand_final_max_angle)*refinement_scales
    max_step=np.deg2rad(3.)*refinement_scales
    target=data['contact_points'].squeeze(2)
    plane=ground_plane(data,model.ground_height)
    best=ref.clone()
    with torch.no_grad():
        verts,joints=native_from_motion(model,best)
        floor=vertex_heights(verts,plane).amin(-1)
        before=(joints[:,:,[28,43]]-target).norm(dim=-1)
        best_error=(before.square()*active).sum(-1)/active.sum(-1).clamp_min(1)
    for _ in range(model.hand_final_iterations):
        with torch.enable_grad():
            leaf=delta.detach().requires_grad_(True)
            candidate=ref.clone()
            candidate[...,:model.pose_dim]=matrix_to_rotation_6d(axis_angle_to_matrix(leaf)@base).flatten(-2)
            _,native=native_from_motion(model,candidate,vertices=False)
            error=(native[:,:,[28,43]]-target).square().sum(-1)
            # Sum across frames: independent IK step size must not shrink with T.
            objective=(error*active).sum()*50 + .01*(leaf.square()*allowed).sum()
            grad=torch.autograd.grad(objective,leaf)[0]*refinement_scales
            delta=model.limit_vectors(leaf.detach()-model.limit_vectors(grad*.005,max_step),upper_bound)*allowed
        with torch.no_grad():
            candidate=ref.clone()
            encoded=matrix_to_rotation_6d(axis_angle_to_matrix(delta)@base).flatten(-2)
            changed=(delta.norm(dim=-1)>0).repeat_interleave(6,dim=-1)
            candidate[...,:model.pose_dim]=torch.where(changed,encoded,ref[...,:model.pose_dim])
            verts,native=native_from_motion(model,candidate)
            error=((native[:,:,[28,43]]-target).square().sum(-1)*active).sum(-1)/active.sum(-1).clamp_min(1)
            acceptable=(error<best_error)&(vertex_heights(verts,plane).amin(-1)>=floor-1e-5)
            best=torch.where(acceptable[...,None],candidate,best)
            best_error=torch.where(acceptable,error,best_error)
    with torch.no_grad():
        _,aux=model._decode_smpl(best)
        best[...,model.param_dim:]=aux.flatten(-2)
        _,native=native_from_motion(model,best,vertices=False)
        after=(native[:,:,[28,43]]-target).norm(dim=-1)
        model.last_hand_metrics={'contact_before_final_ik_m':float(before[active].mean()),
            'contact_after_final_ik_m':float(after[active].mean()),
            'contact_within_2cm_rate':float((after[active]<.02).float().mean()),
            'contact_valid_hand_frames':int(active.sum())}
    return best.detach()
