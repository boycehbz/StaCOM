import math

import torch

import torch.nn.functional as F

REGIONS = ((0, 3, 6, 9, 13, 14), (1,), (2,), (16,), (17,), (18,), (19,))

EXTENDED_REGIONS = REGIONS + ((4,), (5,), (7,10), (8,11), (12,15))

def body_region_indices(body, points_per_region=64, wrist_radius=.10, extended=False,
                        hand_influence_max=.05):
    """Native SMPL-X LBS IDs; exclude hand influence and wrist neighbourhood."""
    weights, template = body.lbs_weights, body.v_template
    dominant = weights.argmax(-1)
    wrists = (body.J_regressor @ template)[[20, 21]]
    safe = torch.cdist(template, wrists).amin(-1) > wrist_radius
    # SMPL-X wrists20/21; fingers25:55. Head/eyes/jaw are not selected regions.
    safe &= (weights[:, 20:22].sum(-1) + weights[:, 25:].sum(-1)) < hand_influence_max
    indices, groups = [], []
    for group, joint_ids in enumerate(EXTENDED_REGIONS if extended else REGIONS):
        mask = torch.zeros_like(safe)
        for joint in joint_ids:
            mask |= dominant == joint
        ids = (mask & safe).nonzero().flatten()
        if not ids.numel():
            raise ValueError(f'No safe SMPL-X vertices in region {group}')
        # Spatial coverage in the canonical template, deterministic farthest sampling.
        selected = [0]
        nearest = (template[ids] - template[ids[0]]).square().sum(-1)
        for _ in range(1, min(points_per_region, ids.numel())):
            chosen = int(nearest.argmax())
            selected.append(chosen)
            nearest = torch.minimum(nearest, (template[ids]-template[ids[chosen]]).square().sum(-1))
        ids = ids[torch.tensor(selected, device=ids.device)]
        indices.append(ids)
        groups.append(torch.full_like(ids, group))
    return torch.cat(indices), torch.cat(groups)

def regional_surface_values(vertices, surface, groups, tolerance=.02, beta=.03,
                            tangent_radius=.05, normal_cosine=.75, region_count=7):
    """Per-frame loss from (...,V,3) and (...,N,6), sharing coordinates.

Nearest selection/confidence are detached; accepted signed distances retain
gradients. No maximum depth cutoff: reliable deep points remain penalized.
"""
    shape = vertices.shape[:-2]
    body = vertices.reshape(-1, vertices.shape[-2], 3)
    obj = surface.detach().reshape(-1, surface.shape[-2], 6)
    values = []
    for start in range(0, len(body), 16):
        v, s = body[start:start+16], obj[start:start+16]
        xyz, normals = s[..., :3], s[..., 3:6]
        normal_length = normals.norm(dim=-1)
        normals = F.normalize(normals, dim=-1)
        with torch.no_grad():
            distance = torch.cdist(v.detach(), xyz)
            distance.masked_fill_(normal_length[:, None] < 1e-6, float('inf'))
            closest, ids = distance.topk(min(3, xyz.shape[1]), largest=False)
        batch = torch.arange(len(v), device=v.device)[:, None, None]
        near_xyz, near_n = xyz[batch, ids], normals[batch, ids]
        delta = v[:, :, None] - near_xyz
        signed = (delta * near_n).sum(-1)
        with torch.no_grad():
            tangent = (delta.detach() - signed.detach()[..., None]*near_n).norm(dim=-1)
            coherent = (near_n * near_n[:, :, :1]).sum(-1).amin(-1) >= normal_cosine
            reliable = coherent & torch.isfinite(closest).all(-1) & (tangent.amax(-1) <= tangent_radius)
            reliable &= (normal_length[:, None] >= 1e-6).sum(-1) >= 3
            # All supporting planes must agree that the point is inside.
            reliable &= (signed.detach() < 0).all(-1)
        depth = torch.relu(-signed[..., 0] - tolerance)
        penalty = F.smooth_l1_loss(depth, torch.zeros_like(depth), beta=beta, reduction='none')
        penalty = penalty * reliable.to(penalty)
        values.append(torch.stack([penalty[:, groups == g].amax(-1)
                                   for g in range(region_count)], -1).mean(-1))
    return torch.cat(values).reshape(shape)

class ObjectPenetration:
    def init_object_penetration(self, config):
        self.object_penetration_enabled = bool(getattr(config, 'object_penetration_enabled', False))
        self.collision_extended = bool(getattr(config, 'collision_extended', False))
        self.collision_midpoints = bool(getattr(config, 'collision_midpoints', False))
        self.collision_midpoint_weight = float(getattr(config, 'collision_midpoint_weight', .5))
        if not math.isfinite(self.collision_midpoint_weight) or self.collision_midpoint_weight < 0:
            raise ValueError('Invalid midpoint collision weight')
        if self.collision_extended and not getattr(self, 'hands_enabled', False):
            raise ValueError('Extended collision supervision requires the round4 decoder')
        if self.collision_midpoints and not self.collision_extended:
            raise ValueError('Midpoint collisions require extended collision supervision')
        for name, default in (('tolerance_m', .02), ('wrist_exclusion_radius_m', .10),
                              ('huber_beta_m', .03), ('tangent_radius_m', .05), ('normal_cosine', .75)):
            setattr(self, 'object_penetration_'+name, float(getattr(config, 'object_penetration_'+name, default)))
        self.object_penetration_frame_stride = int(getattr(config, 'object_penetration_frame_stride', 4))
        self.object_penetration_points_per_region = int(getattr(config, 'object_penetration_points_per_region', 64))
        numeric = [getattr(self, 'object_penetration_'+n) for n in
                   ('tolerance_m', 'wrist_exclusion_radius_m', 'huber_beta_m', 'tangent_radius_m', 'normal_cosine')]
        if not all(math.isfinite(v) for v in numeric) or min(numeric) < 0 or min(numeric[2:4]) <= 0:
            raise ValueError('Invalid object penetration distances')
        if not 0 <= self.object_penetration_normal_cosine <= 1 or min(
                self.object_penetration_frame_stride, self.object_penetration_points_per_region) < 1:
            raise ValueError('Invalid object penetration sampling/confidence')
        if self.object_penetration_enabled:
            indices, groups = body_region_indices(self.smpl.model,
                self.object_penetration_points_per_region, self.object_penetration_wrist_exclusion_radius_m,
                extended=self.collision_extended)
            self.register_buffer('object_penetration_vertices', indices, persistent=False)
            self.register_buffer('object_penetration_groups', groups, persistent=False)

    def object_penetration_input(self, x):
        scale = x.new_zeros(x.shape[-1])
        for region in REGIONS:
            for joint in region:
                scale[joint*6:(joint+1)*6] = 1
        scale[self.pose_dim+10:self.param_dim] = 1  # Translation can move a penetrating body out of the object.
        # No direct wrist/hand, shape, head, lower-leg or auxiliary-joint gradient.
        return x.detach() + (x-x.detach())*scale

    def _object_penetration_loss(self, x, data, t=None, vertices=None):
        if not self.object_penetration_enabled or self.penetration_loss_weight == 0:
            return x.sum()*0
        if getattr(self,'round6_enabled',False):
            from mix.motion.gait.interaction_losses import body_collision_loss
            return body_collision_loss(self,x,data,t,vertices)
        stride = self.object_penetration_frame_stride
        if self.collision_extended:
            if stride != 1:
                raise ValueError('Extended collision checks every frame')
            if vertices is None:
                # Fix shape; root, legs and torso may all resolve collisions.
                start=self.pose_dim
                selected=torch.cat((x[...,:start],x[...,start:start+10].detach(),x[...,start+10:]),-1)
                vertices,_=self._decode_smpl(selected)
            verts=vertices
        else:
            selected = self.object_penetration_input(x[:, ::stride])
            verts, _ = self._decode_smpl(selected)
        verts = verts[:, :, self.object_penetration_vertices]
        surface = data['obj_points'][:, ::stride].detach()
        pose = data.get('motion_frame', data['obj_pose'])[:, ::stride].detach()
        rotation = pose[..., :3, :3]
        xyz = torch.einsum('btji,btnj->btni', rotation, surface[..., :3]-pose[..., None, :3, 3])
        normals = torch.einsum('btji,btnj->btni', rotation, surface[..., 3:6])
        values = regional_surface_values(verts, torch.cat([xyz, normals], -1),
            self.object_penetration_groups, self.object_penetration_tolerance_m,
            self.object_penetration_huber_beta_m, self.object_penetration_tangent_radius_m,
            self.object_penetration_normal_cosine,
            region_count=len(EXTENDED_REGIONS) if self.collision_extended else len(REGIONS))
        mask = data['frame_valid'][:, ::stride].to(x)
        # Use the same per-sample (1-t)^2 convention as the other constraints.
        reduce=lambda v,m:(v*m).sum()/m.sum().clamp_min(1.) if t is None else self.time_reduce(v,m,t)
        loss=reduce(values,mask)
        if self.collision_midpoints and verts.shape[1]>1:
            # Track corresponding body vertices between consecutive samples in
            # the object frame. This catches some crossing paths, not a full
            # continuous collision certificate for rotating/deforming meshes.
            middle=(verts[:,1:]+verts[:,:-1])*.5
            surface_mid=torch.cat(((xyz[:,1:]+xyz[:,:-1])*.5,
                                   F.normalize(normals[:,1:]+normals[:,:-1],dim=-1)),dim=-1)
            swept=regional_surface_values(middle,surface_mid,self.object_penetration_groups,
                self.object_penetration_tolerance_m,self.object_penetration_huber_beta_m,
                self.object_penetration_tangent_radius_m,self.object_penetration_normal_cosine,
                region_count=len(EXTENDED_REGIONS))
            loss=loss+self.collision_midpoint_weight*reduce(swept,mask[:,1:]*mask[:,:-1])
        return loss*self.penetration_loss_weight
