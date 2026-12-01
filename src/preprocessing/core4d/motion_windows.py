"""Build ground-corrected paired windows and the training-only gait bank."""
import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from mix.motion.checkpoint_io import atomic_save
from mix.motion.conditioning import inputs
from mix.motion.data import CORE, CORE_DATA, load_npz
from mix.motion.pair.ground_contact import repair, sole_heights
from mix.motion.pair.sparse_labels import representable_pairs
from mix.motion.pair_dataset import collate_pairs
from mix.paths import DATA_FOLDER, SOURCE_ROOT
from model.backbone import NewMotionModel
from preprocessing.core4d.supervision import paired_window, prepare
from utils import foot_geometry
from utils.body import HandSMPLXModel
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_axis_angle
from utils.storage import sha256, write_json

SUPERVISION = DATA_FOLDER/'motion/core4d/supervision'


class GroundDecoder:
    """SMPL-X and the same local ankle limits used by the paired model."""
    pose_dim, pose_axis_dim, param_dim = 312, 156, 325
    shape_dim, trans_dim = 10, 3
    num_joints, joint_dim, hands_enabled, ground_height = 66, 198, True, 0.
    _encode_motion = NewMotionModel._encode_motion

    def __init__(self):
        self.smpl = HandSMPLXModel('cuda')
        limits = json.loads((SOURCE_ROOT/'configs/motion_base.json').read_text())['foot_pose_limits']
        self.center = torch.deg2rad(torch.tensor(limits['center_deg'], device='cuda'))
        self.radius = torch.deg2rad(torch.tensor(limits['radius_deg'], device='cuda'))
        dominant = self.smpl.model.lbs_weights.argmax(-1)
        self.left_foot_vertices = torch.where((dominant == 7) | (dominant == 10))[0]
        self.right_foot_vertices = torch.where((dominant == 8) | (dominant == 11))[0]

    def constrain_motion(self, motion):
        return foot_geometry.project(motion, self.center, self.radius)

    def rotations(self, motion):
        return foot_geometry.raw_rotations(self.constrain_motion(motion))


def gait_bank(rows):
    """Sample the two training quantiles for each object from the individual view."""
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(Path(row['mesh']).stem, []).extend((2*i, 2*i+1))
    entries = []
    for obj, indices in sorted(groups.items()):
        for idx in (indices[len(indices)//3], indices[2*len(indices)//3]):
            path = SUPERVISION / rows[idx//2]['file']
            with np.load(path) as window:
                actor = idx % 2
                pose = torch.from_numpy(window['pose'][actor]).reshape(-1, 52, 3)
                rotations = axis_angle_to_matrix(pose)
                sole = torch.from_numpy(window['gt_sole_height'][actor])
                n = int(window['frame_valid'][actor].sum())
                for j in range(int(window['event_target_count'][actor])):
                    a, p, z = (float(window['event_target_'+k][actor,j]) for k in ('start','peak','end'))
                    if 0 <= a < p < z < n:
                        entries.append(dict(side=int((window['event_target_first'][actor]+j)%2),
                            start=a, peak=p, end=z, height=float(window['event_target_height'][actor,j]),
                            landing=torch.from_numpy(window['event_target_landing'][actor,j]),
                            rotations=rotations, sole=sole, train_index=idx, object=obj, event=j))
    if {r['side'] for r in entries} != {0, 1}:
        raise ValueError('Training gait templates must cover both feet')
    atomic_save(dict(version=1, split='train', entries=entries), SUPERVISION/'assets/double_train_gait_templates.pt')


@torch.no_grad()
def build():
    prepare()
    meta = json.loads((SUPERVISION/'manifest.json').read_text())
    gait_bank(meta['windows']['train'])
    decoder = GroundDecoder()
    CORE.mkdir(parents=True, exist_ok=True)
    geometry = {}
    for split in ('train', 'calibration'):
        target, marker = CORE/(split+'.pt'), CORE/(split+'.json')
        identity = sha256(SUPERVISION/'manifest.json')
        if marker.is_file():
            prior = json.loads(marker.read_text())
            if prior.get('source') != identity or sha256(target) != prior['sha256']:
                raise ValueError(f'Ground window inputs changed: {target}')
            continue
        pairs, rows = [], []
        sources = {r['source_id']:r for r in meta['windows'][split]}
        for sid, row in sources.items():
            arr = load_npz(CORE_DATA/'sequences'/(sid+'.npz'))
            floor = meta['ground_reference'][sid]['height_m']
            arr['estimated_ground_y_m'] = floor
            n = len(arr['pose'])
            values = paired_window(arr, 0, n, length=n, repair=True)
            key = row['object_key']
            if key not in geometry:
                geometry[key] = {k:torch.from_numpy(v) for k,v in load_npz(SUPERVISION/'geometry'/(key+'.npz')).items()}
            mesh = trimesh.load(row['mesh'], force='mesh', process=False)
            condition = inputs(mesh, arr['obj_pose'], dict(points_unmasked=arr['contact_points'], valid=arr['contact_valid']),
                               {}, row['mesh'], floor)
            people = []
            for actor in (0, 1):
                person = {k:torch.from_numpy(np.array(v[actor])) for k,v in values.items()}
                person.update(obj_bps=condition['obj_bps'][actor], obj_points=condition['obj_points'][actor],
                              object_mesh_path=row['mesh'])
                people.append(person)
            for start, end, part in representable_pairs(people, max_frames=240):
                batch = {k:v.cuda() if torch.is_tensor(v) else v for k,v in collate_pairs([part]).items()}
                motion, _ = repair(decoder, decoder._encode_motion(batch), batch)
                _, aux, native = NewMotionModel._decode_smpl(decoder, decoder.constrain_motion(motion), return_native=True)
                pose = matrix_to_axis_angle(decoder.rotations(motion)).flatten(-2)
                sole, _ = sole_heights(decoder, motion, batch)
                for actor, person in enumerate(part):
                    person.update(pose=pose[actor,:,None].cpu(), native_joints=native[actor].cpu(),
                                  joints=aux[actor].cpu(), gt_sole_height=sole[actor].cpu())
                for a,b,chunk in representable_pairs(part, max_frames=120, offset=start):
                    for item in chunk:
                        item.update(geometry[key])
                    pairs.append(chunk)
                    rows.append(dict(row, ground_window_start=a, ground_window_end=b))
        atomic_save(dict(pairs=pairs, rows=rows), target)
        write_json(marker, dict(source=identity, sha256=sha256(target), windows=len(pairs)))
