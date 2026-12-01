"""Build fixed-frame OMOMO motion windows with geometry-derived hand labels."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from torch.utils.data import default_collate

from mix.motion.data_sources import CONTACT_CACHE, OMOMO, SINGLE_CACHE
from mix.motion.data import FINE
from preprocessing.omomo.grasp_labels import fit_grasp_labels
from preprocessing.omomo.refine_fingers import refine_fingers
from preprocessing.omomo.smooth_fingers import smooth_offsets
from preprocessing.omomo.source_windows import CorrectedMotionDataset
from utils.body import HandSMPLXModel, palm_frames
from utils.distance import geometry_cache, query_distance
from utils.hand_geometry import SparseHandDecoder, convert_condition
from utils.io import atomic_npz, sha256, write_json
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d


@torch.no_grad()
def finalize(smpl, sparse, data, original):
    B, T = data['frame_valid'].shape
    tipids = torch.stack([(sparse.ids == v).nonzero().flatten()[0] for v in smpl.tip_vertices])
    pose=smooth_offsets(data['pose'].squeeze(2),original,smpl.hand_mean,data['frame_valid'])
    six=matrix_to_rotation_6d(axis_angle_to_matrix(pose.reshape(B,T,52,3))).flatten(-2)
    x=torch.cat((six,data['betas'].squeeze(2),data['trans'].squeeze(2),data['joints'].flatten(-2)),-1)
    hand,native=sparse(smpl,x);palm=sparse.palms(hand)
    sd,known=query_distance(hand,data);distance=sd[:,:,tipids].abs().reshape(B,T,2,5)
    depth=torch.stack([(torch.relu(-sd[:,:,sparse.side==h]-.002)*known[:,:,sparse.side==h]).amax(-1) for h in range(2)],-1)
    target=data['contact_points'].squeeze(2)
    tips=hand[:,:,tipids].reshape(B,T,2,5,3)
    direction=torch.nn.functional.normalize(tips-target[...,None,:],dim=-1)
    opposed=((direction[:,:,:,0,None]*direction[:,:,:,1:]).sum(-1)<-.2).sum(-1)>=2
    normal=palm_frames(native)[...,2]*sparse.normal_sign[None,None,:,None]
    good=((palm-target).norm(dim=-1)<.06)&(depth<.005)&known[:,:,tipids].reshape(B,T,2,5).all(-1)
    good&=(distance[...,0]<.025)&((distance[...,1:]<.025).sum(-1)>=2)&opposed
    good&=(normal*data['contact_normals'].squeeze(2)).sum(-1)<-.25
    data['grasp_valid']*=good
    active=data['contact_valid'].squeeze(2)>.5
    data['hand_label_valid']=((data['grasp_valid']>.5)|~active).float()*data['frame_valid'][...,None]
    out=smpl.output(data['betas'].reshape(-1,10),pose.reshape(-1,156),data['trans'].reshape(-1,3))
    data['pose']=pose[:,:,None];data['joints']=smpl.auxiliary_joints(out).reshape(B,T,66,3)
    data['native_joints']=out.joints.reshape(B,T,-1,3)
    # Original clips include vertical scene offsets. Express
    # their actual floor in that same world frame instead of
    # teaching GT feet at +20cm while asserting world floor=0.
    # This is an offline GT label, never a floor estimated from
    # generated feet. Inference still accepts the scene floor.
    dominant=smpl.model.lbs_weights.argmax(-1)
    vertices=out.vertices.reshape(B,T,-1,3)
    transform=data['motion_frame']
    world_y=(vertices*transform[:,:,None,1,:3]).sum(-1)+transform[:,:,None,1,3]
    sides=[((dominant==a)|(dominant==b)).nonzero().flatten() for a,b in ((7,10),(8,11))]
    sole=torch.stack([world_y[:,:,ids].amin(-1) for ids in sides],-1)
    low=sole.amin(-1)
    data['ground_height']=torch.stack([torch.quantile(low[b,data['frame_valid'][b]>.5],.1) for b in range(B)])
    # Diagnostic only, never a support/swing selector.
    data['gt_sole_height']=sole-data['ground_height'][:,None,None]


def build_windows(indices=None, *, output=SINGLE_CACHE, fine_root=FINE):
    """Fit hands jointly in the original four-window batches."""
    torch.set_num_threads(2)
    torch.manual_seed(42)
    dataset = CorrectedMotionDataset(OMOMO, CONTACT_CACHE, split='train')
    selected = range(len(dataset)) if indices is None else sorted(set(indices))
    identity = dict(format='fixed_frame_four_window_hand_fit', source_sha256=sha256(OMOMO/'annot/train.pkl'),
                    indices='all' if indices is None else selected)
    inputs = [Path(__file__), Path(__file__).with_name('refine_fingers.py'),
              Path(__file__).with_name('smooth_fingers.py'), Path(__file__).with_name('grasp_labels.py')]
    identity['code'] = {p.name: sha256(p) for p in inputs}
    marker = output/'preparation_identity.json'
    if marker.exists() and json.loads(marker.read_text()) != identity:
        raise ValueError(f'OMOMO preparation inputs changed: {output}')
    if not marker.exists() and (output/'manifest.json').exists():
        raise FileExistsError(f'Existing window cache uses a different manifest: {output}')
    write_json(marker, identity)
    body = HandSMPLXModel('cuda')
    hands = SparseHandDecoder(body.model).cuda()
    grids, fine_objects = {}, {}
    for begin in range(0, len(selected), 4):
        batch_ids = selected[begin:begin+4]
        paths = [output/'train'/f'{i:05d}.npz' for i in batch_ids]
        objects = [dataset.sequences[i]['meta']['obj_path'] for i in batch_ids]
        for obj in objects:
            if obj in grids:
                continue
            mesh = dataset._load_mesh(obj)
            grid = geometry_cache(mesh, output/'normalized_geometry')
            key = hashlib.sha256(obj.encode()).hexdigest()[:24]
            atomic_npz(output/'object_geometry'/(key+'.npz'), **{k: v.numpy() for k,v in grid.items()})
            fine, fine_key = geometry_cache(mesh, fine_root/'normalized_geometry', 128, return_key=True)
            fine_objects[str(OMOMO/obj)] = dict(key=fine_key, scale=float(fine['collision_scale']),
                                                watertight=bool(fine['collision_watertight']))
            grids[obj] = grid
        if all(p.is_file() for p in paths):
            continue
        samples = []
        for index in batch_ids:
            if dataset.windows[index][:2] != (index, 0):
                raise ValueError('Expected pre-windowed OMOMO annotations')
            sample = dataset[index]
            valid = sample['contact_valid'] * sample['frame_valid'][:, None, None]
            contact = dict(valid=valid, points=sample['contact_points']*valid[..., None],
                           normals=sample['contact_normals']*valid[..., None])
            labels, _ = fit_grasp_labels(body, sample, contact)
            for k in ('pose', 'joints', 'hand_label_valid'):
                sample[k] = torch.from_numpy(labels[k])
            sample.update(contact_points=contact['points'], contact_normals=contact['normals'], contact_valid=valid)
            samples.append(sample)
        batch = {k: v.cuda() for k,v in default_collate(samples).items()}
        data = convert_condition(batch)
        original = data['pose'][:,:,0,:66].clone()
        for b, index in enumerate(batch_ids):
            seq = dataset.sequences[index]
            n = int(data['frame_valid'][b].sum())
            for t, frame in enumerate(seq['frames'][:n]):
                person = next(v for v in frame.values() if isinstance(v,dict) and 'pose' in v)
                original[b,t] = torch.as_tensor(person['pose'].reshape(-1)[:66],device='cuda')
                data['trans'][b,t,0] = torch.as_tensor(person['trans'].reshape(3),device='cuda') - data['motion_frame'][b,t,:3,3]
        data['pose'][:,:,0,:66] = original
        for k in grids[objects[0]]:
            data[k] = torch.stack([grids[obj][k] for obj in objects]).cuda()
        local = batch['contact_points'].squeeze(2)
        hold = torch.ones_like(data['contact_valid'].squeeze(2))
        hold[:,1:] = ((local[:,1:]-local[:,:-1]).norm(dim=-1)<.015).float()
        data['hold_valid'] = hold * data['contact_valid'].squeeze(2)
        data, _ = refine_fingers(body, hands, data, 12)
        finalize(body, hands, data, original)
        for b, path in enumerate(paths):
            values = {k: v[b].detach().cpu().numpy() for k,v in data.items()
                      if not k.startswith('collision_') and k not in ('obj_bps','obj_points')}
            atomic_npz(path, **values)
        if begin % 100 == 0:
            print('OMOMO motion windows', begin+len(paths), len(selected), flush=True)
    write_json(fine_root/'manifest.json', dict(objects=fine_objects))
    write_json(output/'manifest.json', identity)
