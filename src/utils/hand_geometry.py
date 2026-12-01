import torch

from torch import nn

from utils.smplx.lbs import batch_rodrigues, batch_rigid_transform, blend_shapes

from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle, matrix_to_rotation_6d

def motion_frame(data):
    return data.get('motion_frame', data['obj_pose'])

def fixed_frame(obj_pose, frame):
    first=(frame>.5).long().argmax(1)
    origin=obj_pose[torch.arange(len(frame),device=frame.device),first,:3,3].clone()
    origin[:,1]=0
    result=torch.eye(4,device=obj_pose.device,dtype=obj_pose.dtype).expand_as(obj_pose).clone()
    result[...,:3,3]=origin[:,None]
    return result

def transform_points(points, source, destination):
    # Both transforms map coordinates to world; arbitrary point dimensions.
    shape=points.shape
    points=points.reshape(*shape[:2],-1,3)
    world=torch.einsum('btij,btnj->btni',source[...,:3,:3],points)+source[...,None,:3,3]
    out=torch.einsum('btji,btnj->btni',destination[...,:3,:3],world-destination[...,None,:3,3])
    return out.reshape(shape)

def convert_condition(data):
    if 'motion_frame' in data:return data
    result=dict(data);obj=data['obj_pose'];fixed=fixed_frame(obj,data['frame_valid'])
    result['motion_frame']=fixed
    result['contact_points']=transform_points(data['contact_points'],obj,fixed)
    result['contact_normals']=torch.einsum('btij,btahj->btahi',obj[...,:3,:3],data['contact_normals'])
    for key in ('contact_points','contact_normals'):
        result[key]=torch.where(data['contact_valid'][...,None]>.5,result[key],0.)
    return result

def convert_motion(model,x,source,destination):
    """Exact rigid re-expression including the canonical SMPL-X pelvis."""
    y=x.clone();rot=model.rotations(x)
    newroot=destination[...,:3,:3].transpose(-1,-2)@source[...,:3,:3]@rot[:,:,0]
    y[...,:6]=matrix_to_rotation_6d(newroot)
    beta=x[...,312:322]
    dec=model.smpl.joint_decoder
    pelvis=dec.joint_template[0]+torch.einsum('btl,cl->btc',beta,dec.joint_dirs[0,:,:10])
    y[...,322:325]=transform_points((x[...,322:325]+pelvis).unsqueeze(2),source,destination).squeeze(2)-pelvis
    y[...,325:]=transform_points(x[...,325:].reshape(*x.shape[:2],66,3),source,destination).flatten(-2)
    return y

class SparseHandDecoder(nn.Module):
    """Skin every hand/wrist vertex only; no 10k-vertex body allocation."""
    def __init__(self, body):
        super().__init__()
        weights=body.lbs_weights
        masks=[weights[:,20]+weights[:,25:40].sum(-1)>.2,
               weights[:,21]+weights[:,40:55].sum(-1)>.2]
        ids=torch.cat([m.nonzero().flatten() for m in masks])
        self.register_buffer('ids',ids,persistent=False)
        self.register_buffer('side',torch.cat([torch.full((int(m.sum()),),h,dtype=torch.long,device=ids.device) for h,m in enumerate(masks)]),persistent=False)
        self.register_buffer('template',body.v_template[ids],persistent=False)
        self.register_buffer('dirs',torch.cat((body.shapedirs,body.expr_dirs),-1)[ids],persistent=False)
        self.register_buffer('pose_dirs',body.posedirs.reshape(body.posedirs.shape[0],-1,3)[:,ids].flatten(1),persistent=False)
        self.register_buffer('weights',weights[ids],persistent=False)
        # Calibrate palmar side from the statistical flexion direction. In
        # this template palms face roughly -Y, not a presumed +/-Z axis.
        rest=body.J_regressor@body.v_template
        rotation=torch.eye(3,device=ids.device).repeat(1,55,1,1)
        rotation[:,25:40]=axis_angle_to_matrix(body.left_hand_mean.reshape(15,3))
        rotation[:,40:55]=axis_angle_to_matrix(body.right_hand_mean.reshape(15,3))
        curled,_=batch_rigid_transform(rotation,rest[None],body.parents,dtype=rest.dtype)
        from utils.body import palm_frames
        frame_normal=palm_frames(rest[None,None])[0,0,...,2]
        curl=torch.stack([(curled[0,j]-rest[j]).mean(0) for j in ([27,30,33,36],[42,45,48,51])])
        sign=torch.where((frame_normal*curl).sum(-1)>0,1.,-1.)
        anatomical=frame_normal*sign[:,None]
        self.register_buffer('normal_sign',sign,persistent=False)
        self.register_buffer('rest_palm_normal',anatomical,persistent=False)
        normals=torch.as_tensor(__import__('trimesh').Trimesh(body.v_template.detach().cpu().numpy(),body.faces,process=False).vertex_normals.copy(),device=ids.device,dtype=body.v_template.dtype)
        for h,wrist in enumerate((20,21)):
            direction=rest[(28,43)[h]]-rest[wrist]
            fraction=((body.v_template[ids]-rest[wrist])*direction).sum(-1)/direction.square().sum()
            candidates=(self.side==h)&(weights[ids,wrist]>.65)&((normals[ids]*anatomical[h]).sum(-1)>.5)&(fraction>.15)&(fraction<.9)
            if candidates.sum()<4:raise ValueError('Cannot identify palmar surface')
            self.register_buffer('palm_'+str(h),candidates.nonzero().flatten(),persistent=False)

    def forward(self,smpl,x):
        body=smpl.model;shape=x.shape[:2];n=shape[0]*shape[1]
        rot=__import__('utils.rotation_conversions',fromlist=['rotation_6d_to_matrix']).rotation_6d_to_matrix(x[...,:312].reshape(-1,6))
        pose=matrix_to_axis_angle(rot).reshape(n,156)
        full=torch.cat((pose[:,:66],body.jaw_pose.expand(n,-1),body.leye_pose.expand(n,-1),body.reye_pose.expand(n,-1),
                        pose[:,66:111]-body.left_hand_mean,pose[:,111:]-body.right_hand_mean),-1)+body.pose_mean
        beta=torch.cat((x[...,312:322].reshape(n,10),body.expression.expand(n,-1)),-1)
        d=smpl.joint_decoder
        rest=d.joint_template+blend_shapes(beta,d.joint_dirs)
        rotations=batch_rodrigues(full.reshape(-1,3)).reshape(n,-1,3,3)
        native,transforms=batch_rigid_transform(rotations,rest,body.parents,dtype=x.dtype)
        feature=(rotations[:,1:]-torch.eye(3,device=x.device,dtype=x.dtype)).flatten(1)
        posed=self.template+blend_shapes(beta,self.dirs)+(feature@self.pose_dirs).reshape(n,-1,3)
        skin=(self.weights@transforms.reshape(n,-1,16)).reshape(n,-1,4,4)
        vertices=(skin@torch.cat((posed,torch.ones_like(posed[...,:1])),-1)[...,None])[...,:3,0]
        return (vertices+x[...,322:325].reshape(n,1,3)).reshape(*shape,-1,3),native.reshape(*shape,-1,3)+x[...,None,322:325]

    def palms(self,vertices):
        return torch.stack([vertices[:,:,getattr(self,'palm_'+str(h))].mean(-2) for h in range(2)],-2)
